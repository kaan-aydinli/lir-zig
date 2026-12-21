// ════════════════════════════════════════════════════════════════════════════
// IR OPTIMIZER — -O0 / -O1 / -O2 passes over CFG Basic-Block IR
// Includes -O2 Inlining, Cytron SSA mem2reg, Dominator-tree GVN, Natural-loop
// LICM, Algebraic/Strength Reduction, Phi-aware CFG Simplification, DCE, and
// Critical-Edge-Safe SSA Destruction.
// ════════════════════════════════════════════════════════════════════════════

const std = @import("std");
const util = @import("../util.zig");
const ir = @import("ir.zig");

const IROp = ir.IROp;
const IRInst = ir.IRInst;
const IRBlock = ir.IRBlock;
const IRFn = ir.IRFn;
const IRModule = ir.IRModule;
const MAX_INSTS_PER_BLOCK = ir.MAX_INSTS_PER_BLOCK;
const MAX_BLOCKS_PER_FN = ir.MAX_BLOCKS_PER_FN;

pub const OptLevel = enum(u8) {
    O0 = 0,
    O1 = 1,
    O2 = 2,
};

const MAX_TRACKED_VREGS = ir.MAX_VREG_COUNT + 2; // must match the backends
const MAX_PROMOTED_SLOTS = 256;

const StructParamStats = struct { marked: u32 = 0, guards: u32 = 0, fi_dbg: u32 = 0 };

/// Layer 2, SOUND path (section 18.4): one runtime span guard per STRUCT-VALUE
/// parameter, then elide the per-access bounds probes it covers.
///
/// A `struct_t` parameter (IRFn.param_struct_mask) is a struct VALUE: the caller
/// passes a real, non-null, fixed-size allocation that lives inside one chunk
/// (the allocator never splits one allocation across chunks). So a single
/// `bounds_hoist_guard [v, v+max_off)` placed right after the parameter load
/// verifies exactly what every field/deref probe on `v` verified - region
/// membership of the whole span, max_off being the largest constant field extent
/// the function applies (<= the struct size). The guard runs once per call while
/// the accesses run per loop iteration, so it is heavily amortized.
///
/// Raw-pointer parameters (.ptr/.ptr_float/.ptr_byte - e.g. `tele: *f64`) are
/// NOT in the mask: they may be null, are dereferenced conditionally, and have a
/// runtime length below the static max offset - guarding them false-trips (the
/// SIGILL measured in section 18.1). They keep their per-access checks.
///
/// The guard keeps a real runtime check, honoring the unchecked_access invariant
/// (kor/ir.zig); native honors the flag for these four ops since section 17 (Layer
/// 1). A vreg defined more than once, or passed to call_free, is skipped. The
/// guard sits right after the unique def, which dominates every use.
fn elideStructParamChecks(f: *IRFn, st: *StructParamStats) void {
    if (f.block_count == 0 or f.param_struct_mask == 0) return;
    var defs: bhDefs = .{};
    bhBuildDefs(f, &defs);

    // Slots of struct-value parameters.
    var sslot: [8]u32 = undefined;
    var nss: u8 = 0;
    const lim = @min(f.param_count, 8);
    var pi: u32 = 0;
    while (pi < lim) : (pi += 1) {
        if ((f.param_struct_mask & (@as(u8, 1) << @intCast(pi))) == 0) continue;
        const s = f.param_slots[pi];
        if (s == 0 or s > 65535) continue;
        sslot[nss] = s;
        nss += 1;
    }
    if (nss == 0) return;

    var freed: [MAX_TRACKED_VREGS]bool = undefined;
    @memset(freed[0..], false);
    var is_base: [MAX_TRACKED_VREGS]bool = undefined;
    @memset(is_base[0..], false);
    var maxoff: [MAX_TRACKED_VREGS]i64 = undefined;
    @memset(maxoff[0..], 0);
    var guarded: [MAX_TRACKED_VREGS]bool = undefined;
    @memset(guarded[0..], false);

    for (0..f.block_count) |bi| {
        const b = &f.blocks[bi];
        for (0..b.inst_count) |ii| {
            const inst = &b.insts[ii];
            if (inst.op == .call_free and inst.arg_count >= 1 and inst.args[0] < MAX_TRACKED_VREGS) {
                freed[inst.args[0]] = true;
            }
        }
    }

    // pass 1: struct-param base vregs (single def = load_local of a struct slot)
    for (0..f.block_count) |bi| {
        const b = &f.blocks[bi];
        for (0..b.inst_count) |ii| {
            const inst = &b.insts[ii];
            if (inst.op != .load_local or inst.slot == 0) continue;
            const d = inst.dest;
            if (d == 0 or d >= MAX_TRACKED_VREGS) continue;
            if (defs.cnt[d] != 1 or freed[d]) continue;
            var k: u8 = 0;
            var match = false;
            while (k < nss) : (k += 1) {
                if (sslot[k] == inst.slot) {
                    match = true;
                    break;
                }
            }
            if (match) is_base[d] = true;
        }
    }

    // pass 2: span each base needs
    for (0..f.block_count) |bi| {
        const b = &f.blocks[bi];
        for (0..b.inst_count) |ii| {
            const inst = &b.insts[ii];
            const s1 = inst.src1;
            if (s1 == 0 or s1 >= MAX_TRACKED_VREGS or !is_base[s1]) continue;
            const need: i64 = switch (inst.op) {
                .deref_load, .deref_store => 8,
                .field_access, .field_store => @as(i64, inst.field_offset) + 8,
                else => continue,
            };
            if (need > maxoff[s1]) maxoff[s1] = need;
        }
    }

    // pass 3: one guard right after each used base's load (reverse index order)
    for (0..f.block_count) |bi| {
        const b = &f.blocks[bi];
        var ii: usize = b.inst_count;
        while (ii > 0) {
            ii -= 1;
            const inst = &b.insts[ii];
            if (inst.op != .load_local) continue;
            const d = inst.dest;
            if (d == 0 or d >= MAX_TRACKED_VREGS or !is_base[d]) continue;
            if (maxoff[d] <= 0) continue;
            if (defs.blk[d] != @as(u16, @intCast(bi)) or defs.idx[d] != @as(u16, @intCast(ii))) continue;
            if (@as(u32, b.inst_count) + 1 > MAX_INSTS_PER_BLOCK) continue;
            const ins: usize = ii + 1;
            var k: u16 = b.inst_count;
            while (k > ins) : (k -= 1) b.insts[k] = b.insts[k - 1];
            var gargs: [8]u16 = @splat(0);
            gargs[0] = d;
            b.insts[ins] = .{
                .op = .bounds_hoist_guard,
                .args = gargs,
                .arg_count = 1,
                .imm = maxoff[d],
            };
            b.inst_count += 1;
            guarded[d] = true;
            st.guards += 1;
            if ((util.getEnv("LIR_OPTDBG_PROVEN") != null)) {
                std.debug.print("SGUARD fi={d} base={d} maxoff={d}\n", .{ st.fi_dbg, d, maxoff[d] });
            }
        }
    }

    // pass 4: elide probes on guarded bases
    for (0..f.block_count) |bi| {
        const b = &f.blocks[bi];
        for (0..b.inst_count) |ii| {
            const inst = &b.insts[ii];
            const s1 = inst.src1;
            if (s1 == 0 or s1 >= MAX_TRACKED_VREGS or !guarded[s1]) continue;
            switch (inst.op) {
                .deref_load, .deref_store, .field_access, .field_store => {
                    if (!inst.unchecked_access) {
                        inst.unchecked_access = true;
                        st.marked += 1;
                    }
                },
                else => {},
            }
        }
    }
}

pub fn optimize(module: *IRModule, level: OptLevel) void {
    if (level == .O0) return;

    if (level == .O2) {
        var inl_pass: u32 = 0;
        while (inl_pass < 4) : (inl_pass += 1) {
            if (!inlineSmallFunctions(module)) break;
            var fi_cfg: u32 = 0;
            while (fi_cfg < module.fn_count) : (fi_cfg += 1) {
                while (simplifyCFG(&module.fns[fi_cfg])) {}
            }
        }
    }

    var fi: u32 = 0;
    while (fi < module.fn_count) : (fi += 1) {
        optimizeFn(module, fi, level);
    }

    // Collapse the canonical, fully-bounded byte-fill loop into the existing
    // checked bulk primitive. The transform is intentionally limited to a
    // direct malloc allocation, a zero-based unit stride, a constant upper
    // bound/value, and a loop with no other observable work.
    if (level == .O2) {
        if ((util.getEnv("LIR_OPTDBG_MEMSET") != null)) {
            var bs = ByteFillLowerStats{};
            _ = lowerConstantByteFillLoops(module, &bs);
            std.debug.print("MEMSETDBG loops_considered={d} loops_lowered={d}\n", .{ bs.loops_considered, bs.loops_lowered });
        } else _ = lowerConstantByteFillLoops(module, null);
    }

    // Sound access-span hoisting (Issue #2 Option A). It runs last, on the
    // final loop shapes, and rewrites only the loops whose accesses it can
    // bound by one [start, start+len) range that a runtime chunk guard
    // verifies on the loop's entry edge; everything it cannot prove keeps its
    // per-access check. See the BOUNDS-HOIST section below.
    if (level == .O2 and !(util.getEnv("LIR_DISABLE_HOIST") != null)) {
        if ((util.getEnv("LIR_OPTDBG_HOIST") != null)) {
            var hs = BoundsHoistStats{};
            _ = hoistBoundsChecks(module, &hs);
            std.debug.print("HOISTDBG loops_considered={d} loops_hoisted={d} accesses_rewritten={d}\n", .{ hs.loops_considered, hs.loops_hoisted, hs.accesses_rewritten });
        } else _ = hoistBoundsChecks(module, null);
    }

    // One check per address, not one per access. Runs after span hoisting so it
    // only ever looks at accesses that kept their per-access check: an access
    // hoisting already proved is `unchecked_access` and establishes no anchor.
    // See the REDUNDANT ACCESS CHECKS section below.
    // Then fold runs of adjacent checks into one span check, which is what lets
    // a four-column loop - four independent accumulator chains - pay one address
    // check per four columns instead of four. See SPAN COALESCING.
    if (level == .O2) {
        var fi_c: u32 = 0;
        while (fi_c < module.fn_count) : (fi_c += 1) {
            _ = spanCoalesce(&module.fns[fi_c]);
        }
    }
    if (level == .O2) _ = dedupAccessChecks(module);

    // A struct literal allocates a block that nothing in the language frees, so
    // one executed per loop iteration grows RSS without bound. Runs last, on the
    // final CFG, and only where the block provably cannot be reachable after
    // its last use. See PROVABLY-LOCAL STRUCT BLOCKS below.
    if (level != .O0) _ = freeProvenLocalStructs(module);

    // Layer 2 (section 18.4): one span guard per struct-value parameter, then
    // elide the per-access probes it covers. Sound: a struct_t parameter is a
    // non-null, fixed-size allocation inside one chunk; raw-pointer parameters
    // are excluded (nullable, dynamic length) and stay checked.
    if (level == .O2) {
        var sst = StructParamStats{};
        var fi_s: u32 = 0;
        while (fi_s < module.fn_count) : (fi_s += 1) {
            sst.fi_dbg = fi_s;
            elideStructParamChecks(&module.fns[fi_s], &sst);
        }
        if ((util.getEnv("LIR_OPTDBG_PROVEN") != null)) {
            std.debug.print("PROVENDBG guards_inserted={d} accesses_unchecked={d}\n", .{ sst.guards, sst.marked });
        }
    }

    // Per-function census of the access checks that SURVIVED hoist+dedup:
    // bulk accesses still carrying a per-access probe vs unchecked_access.
    if ((util.getEnv("LIR_OPTDBG_CHECKS") != null)) {
        var cf: u32 = 0;
        while (cf < module.fn_count) : (cf += 1) {
            const fn_c = &module.fns[cf];
            var n_checked: u32 = 0;
            var n_unchecked: u32 = 0;
            var cb: u32 = 0;
            while (cb < fn_c.block_count) : (cb += 1) {
                var ci: usize = 0;
                while (ci < fn_c.blocks[cb].inst_count) : (ci += 1) {
                    const in_c = &fn_c.blocks[cb].insts[ci];
                    const is_acc = switch (in_c.op) {
                        .deref_load, .deref_store, .load_mem, .store_mem, .field_access, .field_store => true,
                        else => false,
                    };
                    if (!is_acc) continue;
                    if (in_c.unchecked_access) n_unchecked += 1 else n_checked += 1;
                }
            }
            if (n_checked + n_unchecked == 0) continue;
            var nm: []const u8 = "?";
            if (fn_c.source_id < module.source_count) {
                const stext = module.sources[fn_c.source_id];
                if (fn_c.name_start + fn_c.name_len <= stext.len) nm = stext[fn_c.name_start .. fn_c.name_start + fn_c.name_len];
            }
            std.debug.print("CHKDBG[{d}] {s} checked={d} unchecked={d}\n", .{ cf, nm, n_checked, n_unchecked });
        }
    }
}

fn optimizeFn(module: *IRModule, fi: u32, level: OptLevel) void {
    const f = &module.fns[fi];
    // ── -O1 Pipeline ────────────────────────────────────────────
    // -O1 used to run local passes only, which left parameters and loop
    // variables in memory: the same function could run 2.4x slower than at -O2.
    // It now builds SSA (that is what actually moves values into registers) but
    // skips the passes whose runtime payoff does not pay for their compile time:
    // inlining, global value numbering, loop-invariant hoisting, unrolling and
    // loop rotation.
    if (level == .O1) {
        _ = localStoreToLoadForward(f);
        _ = localConstantFoldAndLVN(f);
        _ = simplifyCFG(f);
        _ = mem2reg(f);
        _ = sparseConditionalConstantPropagation(f);
        _ = simplifyCFG(f);
        _ = simplifyTrivialPhis(f);
        _ = threadCondBoolDiamondFixpoint(f);
        _ = foldPow2ModZeroTest(f);
        _ = correlatedPow2DivToShift(f);
        _ = ifConversion(f);
        _ = localConstantFoldAndLVN(f);
        _ = sparseConditionalConstantPropagation(f);
        _ = simplifyCFG(f);
        _ = globalCopyPropagate(f);
        _ = simplifyCFG(f);
        _ = destructSSA(f);
        _ = reorderBlocksRPO(f);
        _ = coalesceCopiesPostSSA(f);
        _ = localConstantFoldAndLVN(f);
        _ = deadCodeElimination(f, .O1);
        _ = localConstantFoldAndLVN(f);
        _ = deadCodeElimination(f, .O1);
        _ = simplifyCFG(f);
        _ = deadCodeElimination(f, .O1);
        _ = reorderBlocksRPO(f);
        _ = unrollCountedLoops(f);
        _ = coalesceCopiesPostSSA(f);
        _ = propagateTrivialCopies(f);
        _ = localConstantFoldAndLVN(f);
        _ = deadCodeElimination(f, .O1);
        _ = sinkCompareToConsumer(f);
        return;
    }

    // ── -O2 Pipeline ────────────────────────────────────────────
    // 1. Pre-SSA cleanup
    _ = selfTailCallOpt(module, fi);
    _ = localStoreToLoadForward(f);
    _ = localConstantFoldAndLVN(f);
    _ = globalCopyPropagate(f);
    _ = simplifyCFG(f);

    // 2. Full SSA construction (mem2reg) across CFG
    const ssa_built = mem2reg(f);
    _ = associativeTailRecursionOpt(module, fi);

    // 3. Iterative SSA optimization loop (GVN + LICM + Folding + CFG + DCE)
    var iter: u32 = 0;
    while (iter < 8) : (iter += 1) {
        var changed = false;
        if (!ssa_built) {
            if (promoteEntrySingleDefSlots(f)) changed = true;
            if (localStoreToLoadForward(f)) changed = true;
        }
        if (simplifyTrivialPhis(f)) changed = true;
        if (sparseConditionalConstantPropagation(f)) changed = true;
        // Read branch conditions as facts before the diamond they guard can
        // be if-converted away: threading the short-circuit boolean removes
        // the flag, and the remainder/division correlation needs the
        // `x % 2^k == 0` test to still be a branch on a single-predecessor
        // edge.
        //
        // NOTE: no simplifyCFG here on purpose. Running simplifyCFG at this
        // early point in the -O2 loop miscompiles: inserting that one call,
        // with none of the three passes above enabled, drops
        // ai/tests/30_noema_training_data from 9/9 to 7/9 and
        // ai/tests/37_noema_multimodal from 17/17 to 13/17 on all three
        // backends. The unreachable blocks these passes leave behind are
        // collected by the simplifyCFG that already runs later in the same
        // iteration, so nothing is lost by not calling it twice.
        // Tracked as Issue #7 (early-position simplifyCFG miscompile).
        if (threadCondBoolDiamondFixpoint(f)) changed = true;
        if (foldPow2ModZeroTest(f)) changed = true;
        if (correlatedPow2DivToShift(f)) changed = true;
        if (ifConversion(f)) changed = true;
        if (localConstantFoldAndLVN(f)) changed = true;
        if (sparseConditionalConstantPropagation(f)) changed = true;
        if (globalValueNumbering(f)) changed = true;
        // Numbering merges duplicate bounds checks into one shared boolean, which
        // leaves a second branch reading a vreg defined in another block and
        // costs codegen the cmp+jcc fusion. Fold the branches whose condition the
        // incoming edges already proved, before the copy passes and the CFG
        // cleanup in this same iteration collect what the fold makes dead.
        if (foldProvenCondJumps(f)) changed = true;
        if (globalCopyPropagate(f)) changed = true;
        if (simplifyCFG(f)) changed = true;
        if (loopInvariantCodeMotion(f)) changed = true;
        if (deadCodeElimination(f, .O2)) changed = true;
        if (!changed) break;
    }

    // 4. Out-of-SSA destruction & final cleanup
    if (scalarEvolutionClosedForm(f)) {
        _ = deadCodeElimination(f, .O2);
    }
    if (hasAnyPhi(f)) {
        destructSSA(f);
    }
    _ = deadCodeElimination(f, .O2);
    _ = reorderBlocksRPO(f);
    _ = coalesceCopiesPostSSA(f);
    _ = deadCodeElimination(f, .O2);
    _ = simplifyCFG(f);
    _ = rotateLoops(f);
    _ = coalesceCopiesPostSSA(f);
    _ = localConstantFoldAndLVN(f);
    _ = deadCodeElimination(f, .O2);
    _ = simplifyCFG(f);
    _ = reorderBlocksRPO(f);
    _ = unrollCountedLoops(f);
    _ = propagateTrivialCopies(f);

    var post_iter: u32 = 0;
    while (post_iter < 4) : (post_iter += 1) {
        var changed = false;
        // Before the copy passes get another look: they happily propagate
        // through one arm of a diamond and leave the other, which breaks the
        // both-arms-are-copies shape this needs.
        if (diamondCopiesToSelect(f)) changed = true;
        if (globalCopyPropagate(f)) changed = true;
        if (coalesceCopiesPostSSA(f)) changed = true;
        if (localConstantFoldAndLVN(f)) changed = true;
        if (simplifyCFG(f)) changed = true;
        if (deadCodeElimination(f, .O2)) changed = true;
        if (!changed) break;
    }
    _ = reorderBlocksRPO(f);
    // Bounds-check hoisting runs after every loop transformation, so the loop
    // shape it reasons about is final: rotation and unrolling change trip
    // counts and preheaders, and hoisting before them would target a preheader
    // that no longer exists.
    // Codegen fuses `cmp` + `select`/`cond_jump` into one cmov/jcc only when the
    // pair is adjacent. Run last, after every pass that could re-separate them.
    _ = sinkCompareToConsumer(f);
}

// ════════════════════════════════════════════════════════════════════════════
// Function Inlining (-O2)
// ════════════════════════════════════════════════════════════════════════════

fn countFnInsts(f: *const IRFn) u32 {
    var total: u32 = 0;
    for (0..f.block_count) |bi| total += f.blocks[bi].inst_count;
    return total;
}

/// Instruction budget for inlining. The default keeps code growth modest for
/// functions that are called from many places; a function with a single call
/// site cannot increase total code size by more than its own body, so it gets a
/// larger budget (a small function invoked once is pure call overhead: argument
/// setup, prologue/epilogue, and no constant propagation into the callee). This
/// is what lets the compiler turn `f(20000000)` into a loop with the bound as a
/// constant instead of a parameter.
const INLINE_MAX_INSTS = 56;
const INLINE_MAX_INSTS_SINGLE_CALL = 120;
/// `@fuse` / `@fuse_opt` functions are explicit fusion stages: the inliner
/// accepts them up to this larger budget even with several call sites.
const INLINE_MAX_INSTS_FUSED = 200;

fn countCallSites(module: *const IRModule, callee: u32) u32 {
    var sites: u32 = 0;
    for (0..module.fn_count) |fi| {
        const f = &module.fns[fi];
        for (0..f.block_count) |bi| {
            for (0..f.blocks[bi].inst_count) |ii| {
                const inst = f.blocks[bi].insts[ii];
                if (inst.op == .call and inst.callee_fn_idx >= 0 and
                    @as(u32, @intCast(inst.callee_fn_idx)) == callee)
                {
                    sites += 1;
                }
            }
        }
    }
    return sites;
}

/// True when `f` contains no call at all and nothing it could call is
/// reachable from it. Such a function can be inlined into an arbitrary caller
/// without dragging a call site along with it, so it is always small enough in
/// the only sense that matters for a leaf: its own instruction count.
fn isCallFreeLeaf(f: *const IRFn) bool {
    for (0..f.block_count) |bi| {
        const b = &f.blocks[bi];
        for (0..b.inst_count) |ii| {
            const op = b.insts[ii].op;
            if (op == .call or op == .call_indirect) return false;
        }
    }
    return true;
}

/// Functions that become call-free once their callees are inlined, computed as
/// a fixpoint: a function is in the set if every call it makes targets a member
/// of the set. `mul` calls `fabs` and `mul_sat`; `mul_sat` calls `fabs`; so all
/// three are in the closure even though only `fabs` is a leaf today.
fn computeLeafClosure(module: *const IRModule, out: *[ir.MAX_FNS]bool) void {
    for (0..module.fn_count) |i| out[i] = isCallFreeLeaf(&module.fns[i]);
    var changed = true;
    var rounds: u32 = 0;
    while (changed and rounds < 32) : (rounds += 1) {
        changed = false;
        for (0..module.fn_count) |i| {
            if (out[i]) continue;
            const f = &module.fns[i];
            var ok = true;
            outer: for (0..f.block_count) |bi| {
                const b = &f.blocks[bi];
                for (0..b.inst_count) |ii| {
                    const inst = b.insts[ii];
                    if (inst.op == .call_indirect) {
                        ok = false;
                        break :outer;
                    }
                    if (inst.op != .call) continue;
                    const ci = inst.callee_fn_idx;
                    if (ci < 0) {
                        ok = false;
                        break :outer;
                    }
                    const idx: u32 = @intCast(ci);
                    if (idx >= module.fn_count or !out[idx]) {
                        ok = false;
                        break :outer;
                    }
                }
            }
            if (ok) {
                out[i] = true;
                changed = true;
            }
        }
    }
}

/// Same check as `fnInlineEligible` but tolerant of calls: a function in the
/// leaf closure will itself become call-free once its own callees are inlined,
/// so the "must not contain a call" rule does not apply. Everything that makes
/// splicing hard (phis, stack slots, address-taken locals) still does.
/// Keep multi-branch floating-point predicates out of the inliner for now.
/// Cloning such a helper into a loop changes CFG shape in ways that have
/// triggered O2 differential failures in the phi-wave/ETD regression programs;
/// single-compare arithmetic helpers remain eligible for inlining.
fn hasComplexFloatPredicate(f: *const IRFn) bool {
    var comparisons: u8 = 0;
    for (0..f.block_count) |bi| {
        const b = &f.blocks[bi];
        for (0..b.inst_count) |ii| {
            switch (b.insts[ii].op) {
                .fcmp_eq, .fcmp_ne, .fcmp_lt, .fcmp_le, .fcmp_gt, .fcmp_ge => {
                    comparisons += 1;
                    if (comparisons > 1) return true;
                },
                else => {},
            }
        }
    }
    return false;
}

fn fnInlineEligibleLeaf(f: *const IRFn, max_insts: u32) bool {
    if (hasComplexFloatPredicate(f)) return false;
    if (f.block_count == 0 or f.block_count > 8) return false;
    if (f.total_locals > 48) return false;
    const total = countFnInsts(f);
    if (total == 0 or total > max_insts) return false;
    for (0..f.block_count) |bi| {
        const b = &f.blocks[bi];
        for (0..b.inst_count) |ii| {
            const op = b.insts[ii].op;
            if (op == .phi or op == .alloca or op == .addr_of or op == .call_indirect) return false;
        }
    }
    return true;
}

fn fnInlineEligible(f: *const IRFn, max_insts: u32) bool {
    if (hasComplexFloatPredicate(f)) return false;
    if (f.block_count == 0 or f.block_count > 8) return false;
    if (f.total_locals > 48) return false;
    const total = countFnInsts(f);
    if (total == 0 or total > max_insts) return false;
    for (0..f.block_count) |bi| {
        const b = &f.blocks[bi];
        for (0..b.inst_count) |ii| {
            const op = b.insts[ii].op;
            if (op == .phi or op == .alloca or op == .addr_of or op == .call or op == .call_indirect) return false;
        }
    }
    return true;
}

fn inlineSmallFunctions(module: *IRModule) bool {
    var changed = false;
    var eligible: [ir.MAX_FNS]bool = @splat(false);
    var leaves: [ir.MAX_FNS]bool = @splat(false);
    computeLeafClosure(module, &leaves);
    for (0..module.fn_count) |i| {
        // A single-call-site callee is inlined even when larger, because total
        // code size cannot shrink by keeping the call.
        var max_insts: u32 = if (countCallSites(module, @intCast(i)) <= 1)
            INLINE_MAX_INSTS_SINGLE_CALL
        else
            INLINE_MAX_INSTS;
        if (module.fns[i].accel.fuse != 0) max_insts = INLINE_MAX_INSTS_FUSED;
        eligible[i] = fnInlineEligible(&module.fns[i], max_insts);
        // A function that only calls call-free leaves becomes call-free once
        // those are inlined, so the block-splitting ceiling does not apply and
        // only the instruction budget does. Without this, helpers like Q32.32
        // `mul` (which calls `fabs` and `mul_sat`) are never inlined and every
        // multiply in a hot loop stays a real call: measured at 4.2 ns/edge,
        // 2.17x on `b_forward`.
        if (!eligible[i] and leaves[i]) {
            eligible[i] = fnInlineEligibleLeaf(&module.fns[i], INLINE_MAX_INSTS_SINGLE_CALL);
        }
    }

    var fi: u32 = 0;
    while (fi < module.fn_count) : (fi += 1) {
        var f = &module.fns[fi];
        var inlined_count: u32 = 0;
        var bi: u16 = 0;
        while (bi < f.block_count and inlined_count < 32) : (bi += 1) {
            var ii: u16 = 0;
            while (ii < f.blocks[bi].inst_count) : (ii += 1) {
                const inst = f.blocks[bi].insts[ii];
                if (inst.op != .call or inst.callee_fn_idx < 0) continue;
                const callee_i: u32 = @intCast(inst.callee_fn_idx);
                if (callee_i == fi or callee_i >= module.fn_count) continue;
                if (!eligible[callee_i]) continue;

                const c = &module.fns[callee_i];
                if (f.block_count + c.block_count + 2 > MAX_BLOCKS_PER_FN) continue;
                if (f.vreg_count + c.vreg_count + 8 >= MAX_TRACKED_VREGS) continue;
                if (f.total_locals + c.total_locals + 4 > 250) continue;

                // Do not inline if caller would lose self-tail-call? Never happens since c != fi.
                // Check caller block tail copy room for param stores
                if (@as(u32, ii) + @as(u32, c.param_count) + 2 >= MAX_INSTS_PER_BLOCK) continue;

                const vreg_off: u16 = f.vreg_count;
                const slot_off: u16 = @intCast(f.total_locals);
                const blk_off: u16 = f.block_count;
                const after_bi: u16 = blk_off + c.block_count;

                // Move caller instructions after call (ii+1..) into after_bi
                var after_blk = IRBlock{ .label = after_bi, .inst_count = 0 };
                const orig_count = f.blocks[bi].inst_count;
                var tail_k: u16 = ii + 1;
                while (tail_k < orig_count) : (tail_k += 1) {
                    after_blk.insts[after_blk.inst_count] = f.blocks[bi].insts[tail_k];
                    after_blk.inst_count += 1;
                }

                // Truncate caller block at `ii`, emit param stores and jump to callee entry
                f.blocks[bi].inst_count = ii;
                const call_dest = inst.dest;
                const pcnt = @min(inst.arg_count, @as(u8, @intCast(c.param_count)));
                for (0..pcnt) |pi| {
                    const pslot: u16 = @intCast(c.param_slots[pi] + slot_off);
                    f.blocks[bi].insts[f.blocks[bi].inst_count] = .{
                        .op = .store_local,
                        .src1 = inst.args[pi],
                        .slot = pslot,
                    };
                    f.blocks[bi].inst_count += 1;
                }
                f.blocks[bi].insts[f.blocks[bi].inst_count] = .{
                    .op = .jump,
                    .target_block = blk_off,
                };
                f.blocks[bi].inst_count += 1;

                // Clone callee blocks
                for (0..c.block_count) |cbi| {
                    var nb = c.blocks[cbi];
                    nb.label = blk_off + @as(u16, @intCast(cbi));
                    var new_len: u16 = 0;
                    for (0..nb.inst_count) |cii| {
                        var ci = nb.insts[cii];
                        if (ci.dest > 0) ci.dest += vreg_off;
                        if (ci.src1 > 0) ci.src1 += vreg_off;
                        if (ci.src2 > 0) ci.src2 += vreg_off;
                        for (0..@min(ci.arg_count, ci.args.len)) |ai| {
                            if (ci.args[ai] > 0) ci.args[ai] += vreg_off;
                        }
                        if (ci.slot > 0) ci.slot += slot_off;

                        if (ci.op == .ret) {
                            if (call_dest != 0 and ci.src1 != 0) {
                                nb.insts[new_len] = .{ .op = .copy, .dest = call_dest, .src1 = ci.src1 };
                                new_len += 1;
                            } else if (call_dest != 0) {
                                nb.insts[new_len] = .{ .op = .const_int, .dest = call_dest, .imm = 0 };
                                new_len += 1;
                            }
                            nb.insts[new_len] = .{ .op = .jump, .target_block = after_bi };
                            new_len += 1;
                            continue;
                        }
                        if (ci.op == .jump) {
                            ci.target_block += blk_off;
                        } else if (ci.op == .cond_jump) {
                            ci.target_block += blk_off;
                            ci.alt_block += blk_off;
                        }
                        nb.insts[new_len] = ci;
                        new_len += 1;
                    }
                    nb.inst_count = new_len;
                    f.blocks[blk_off + @as(u16, @intCast(cbi))] = nb;
                }
                f.blocks[after_bi] = after_blk;
                f.block_count = after_bi + 1;
                f.vreg_count += c.vreg_count;
                f.total_locals += c.total_locals;

                // Propagate addr_taken flags
                for (1..@min(c.total_locals + 1, c.local_addr_taken.len)) |s| {
                    if (s + slot_off < f.local_addr_taken.len and c.local_addr_taken[s]) {
                        f.local_addr_taken[s + slot_off] = true;
                    }
                }

                inlined_count += 1;
                changed = true;
                break; // Block was split; outer loop visits remaining blocks (including after_bi)
            }
        }
    }
    return changed;
}

// ════════════════════════════════════════════════════════════════════════════
// CFG / Dominators Helpers
// ════════════════════════════════════════════════════════════════════════════

const CFGInfo = struct {
    n: u16 = 0,
    preds: [MAX_BLOCKS_PER_FN][32]u16 = undefined,
    pred_cnt: [MAX_BLOCKS_PER_FN]u16 = @splat(0),
    pred_overflow: bool = false,
    rpo: [MAX_BLOCKS_PER_FN]u16 = @splat(0),
    rpo_pos: [MAX_BLOCKS_PER_FN]i16 = @splat(-1),
    rpo_len: u16 = 0,
    idom: [MAX_BLOCKS_PER_FN]i16 = @splat(-1),
    dom_children: [MAX_BLOCKS_PER_FN][MAX_BLOCKS_PER_FN]u16 = undefined,
    dom_child_cnt: [MAX_BLOCKS_PER_FN]u16 = @splat(0),
    df: [MAX_BLOCKS_PER_FN]u128 = @splat(0),
};

fn getSuccs(b: *const IRBlock, out: *[2]u16) u8 {
    if (b.inst_count == 0) return 0;
    const term = b.insts[b.inst_count - 1];
    if (term.op == .jump) {
        out[0] = term.target_block;
        return 1;
    }
    if (term.op == .cond_jump) {
        out[0] = term.target_block;
        if (term.alt_block != term.target_block) {
            out[1] = term.alt_block;
            return 2;
        }
        return 1;
    }
    return 0;
}

fn buildCFGInfo(f: *const IRFn, info: *CFGInfo) void {
    const n = f.block_count;
    info.n = n;
    info.pred_overflow = false;
    @memset(&info.pred_cnt, 0);
    @memset(&info.rpo_pos, -1);
    @memset(&info.idom, -1);
    @memset(&info.dom_child_cnt, 0);
    @memset(&info.df, 0);
    info.rpo_len = 0;
    // Dominance and frontier sets use u128 bitsets. Large functions still
    // receive empty CFG metadata so callers safely fall back to local passes.
    if (n == 0 or n > 128) return;

    // Build preds
    for (0..n) |bi| {
        var succs: [2]u16 = undefined;
        const sc = getSuccs(&f.blocks[bi], &succs);
        for (0..sc) |si| {
            const s = succs[si];
            if (s < n) {
                if (info.pred_cnt[s] < 32) {
                    info.preds[s][info.pred_cnt[s]] = @intCast(bi);
                    info.pred_cnt[s] += 1;
                } else {
                    info.pred_overflow = true;
                }
            }
        }
    }

    // Iterative post-order DFS from B0
    var visited: [MAX_BLOCKS_PER_FN]bool = @splat(false);
    var post: [MAX_BLOCKS_PER_FN]u16 = undefined;
    var post_len: u16 = 0;
    var stack_blk: [MAX_BLOCKS_PER_FN]u16 = undefined;
    var stack_si: [MAX_BLOCKS_PER_FN]u8 = undefined;
    var sp: usize = 0;

    visited[0] = true;
    stack_blk[0] = 0;
    stack_si[0] = 0;
    sp = 1;

    while (sp > 0) {
        const cur = stack_blk[sp - 1];
        const si = stack_si[sp - 1];
        var succs: [2]u16 = undefined;
        const sc = getSuccs(&f.blocks[cur], &succs);
        if (si < sc) {
            stack_si[sp - 1] = si + 1;
            const nxt = succs[si];
            if (nxt < n and !visited[nxt]) {
                visited[nxt] = true;
                stack_blk[sp] = nxt;
                stack_si[sp] = 0;
                sp += 1;
            }
        } else {
            sp -= 1;
            post[post_len] = cur;
            post_len += 1;
        }
    }

    // Reverse post-order
    info.rpo_len = post_len;
    for (0..post_len) |i| {
        const b = post[post_len - 1 - i];
        info.rpo[i] = b;
        info.rpo_pos[b] = @intCast(i);
    }

    // Cooper-Harvey-Kennedy iterative dominators
    info.idom[0] = 0;
    var changed = true;
    while (changed) {
        changed = false;
        var ri: usize = 1;
        while (ri < info.rpo_len) : (ri += 1) {
            const b = info.rpo[ri];
            var new_idom: i16 = -1;
            for (0..info.pred_cnt[b]) |pi| {
                const p = info.preds[b][pi];
                if (info.idom[p] != -1) {
                    if (new_idom == -1) {
                        new_idom = @intCast(p);
                    } else {
                        new_idom = intersectDom(info, @intCast(p), new_idom);
                    }
                }
            }
            if (new_idom != -1 and info.idom[b] != new_idom) {
                info.idom[b] = new_idom;
                changed = true;
            }
        }
    }

    // Dom children
    for (1..n) |bi| {
        const id = info.idom[bi];
        if (id >= 0) {
            const parent: usize = @intCast(id);
            if (parent != bi and info.dom_child_cnt[parent] < MAX_BLOCKS_PER_FN) {
                info.dom_children[parent][info.dom_child_cnt[parent]] = @intCast(bi);
                info.dom_child_cnt[parent] += 1;
            }
        }
    }

    // Dominance frontiers
    for (0..n) |bi| {
        if (info.pred_cnt[bi] >= 2 and info.idom[bi] >= 0) {
            for (0..info.pred_cnt[bi]) |pi| {
                var runner: i16 = @intCast(info.preds[bi][pi]);
                while (runner >= 0 and runner != info.idom[bi]) {
                    const ru: usize = @intCast(runner);
                    info.df[ru] |= (@as(u128, 1) << @intCast(bi));
                    const next_r = info.idom[ru];
                    if (next_r == runner) break;
                    runner = next_r;
                }
            }
        }
    }
}

fn intersectDom(info: *const CFGInfo, b1_in: i16, b2_in: i16) i16 {
    var f1 = b1_in;
    var f2 = b2_in;
    while (f1 != f2) {
        while (info.rpo_pos[@intCast(f1)] > info.rpo_pos[@intCast(f2)]) {
            const next = info.idom[@intCast(f1)];
            if (next < 0 or next == f1) return 0;
            f1 = next;
        }
        while (info.rpo_pos[@intCast(f2)] > info.rpo_pos[@intCast(f1)]) {
            const next = info.idom[@intCast(f2)];
            if (next < 0 or next == f2) return 0;
            f2 = next;
        }
    }
    return f1;
}

fn dominates(info: *const CFGInfo, a: u16, b: u16) bool {
    var cur: i16 = @intCast(b);
    while (cur >= 0) {
        if (cur == @as(i16, @intCast(a))) return true;
        if (cur == 0) break;
        const p = info.idom[@intCast(cur)];
        if (p == cur) break;
        cur = p;
    }
    return false;
}

// ════════════════════════════════════════════════════════════════════════════
// Cytron SSA mem2reg (-O2)
// ════════════════════════════════════════════════════════════════════════════

const RenameUndoEntry = struct { slot: u16, prev_vreg: u16 };

fn mem2reg(f: *IRFn) bool {
    if (f.block_count == 0 or f.block_count > 128 or f.total_locals == 0 or f.total_locals >= MAX_PROMOTED_SLOTS) return false;
    // Leave ample room for critical-edge splitting during destructSSA
    if (f.block_count + 24 > 128) return false;
    // Skip if already contains phis or has blocks near capacity
    if (hasAnyPhi(f)) return false;

    var cfg: CFGInfo = undefined;
    buildCFGInfo(f, &cfg);
    if (cfg.pred_overflow) return false;

    // Bail out if any reachable block has >8 predecessors (phi args limit)
    for (0..f.block_count) |bi| {
        if (cfg.pred_cnt[bi] > 8 and cfg.rpo_pos[bi] >= 0) return false;
    }

    var promotable: [MAX_PROMOTED_SLOTS]bool = @splat(false);
    var slot_read: [MAX_PROMOTED_SLOTS]bool = @splat(false);
    var is_param: [MAX_PROMOTED_SLOTS]bool = @splat(false);
    var def_blocks: [MAX_PROMOTED_SLOTS]u128 = @splat(0);

    for (1..f.total_locals + 1) |s| {
        if (s < f.local_addr_taken.len and !f.local_addr_taken[s]) {
            promotable[s] = true;
        }
    }
    for (0..@min(f.param_count, f.param_slots.len)) |pi| {
        const ps = f.param_slots[pi];
        if (ps > 0 and ps < MAX_PROMOTED_SLOTS) {
            is_param[ps] = true;
            def_blocks[ps] |= 1; // B0 defines params on entry
        }
    }

    // Disqualify slots touched by addr_of / alloca, and collect def blocks
    for (0..f.block_count) |bi| {
        const b = &f.blocks[bi];
        for (0..b.inst_count) |ii| {
            const inst = b.insts[ii];
            switch (inst.op) {
                .addr_of, .alloca => {
                    if (inst.slot > 0 and inst.slot < MAX_PROMOTED_SLOTS) promotable[inst.slot] = false;
                },
                .load_local => {
                    if (inst.slot > 0 and inst.slot < MAX_PROMOTED_SLOTS) slot_read[inst.slot] = true;
                },
                .store_local => {
                    if (inst.slot > 0 and inst.slot < MAX_PROMOTED_SLOTS) {
                        def_blocks[inst.slot] |= (@as(u128, 1) << @intCast(bi));
                    }
                },
                else => {},
            }
        }
    }

    // Inject a single entry load_local at start of B0 for read promotable params
    // ONLY if B0 has room and enough vregs remain.
    var param_load_count: u16 = 0;
    var active_param_slots: [8]u32 = @splat(0);
    for (0..@min(f.param_count, f.param_slots.len)) |pi| {
        const ps = f.param_slots[pi];
        if (ps > 0 and ps < MAX_PROMOTED_SLOTS and promotable[ps] and slot_read[ps]) {
            active_param_slots[param_load_count] = ps;
            param_load_count += 1;
        }
    }
    if (param_load_count > 0) {
        if (@as(u32, f.blocks[0].inst_count) + param_load_count >= MAX_INSTS_PER_BLOCK) {
            for (0..param_load_count) |k| promotable[active_param_slots[k]] = false;
            param_load_count = 0;
        } else {
            // Shift B0 instructions down by param_load_count
            var bi_move: usize = f.blocks[0].inst_count;
            while (bi_move > 0) {
                bi_move -= 1;
                f.blocks[0].insts[bi_move + param_load_count] = f.blocks[0].insts[bi_move];
            }
            f.blocks[0].inst_count += param_load_count;
            for (0..param_load_count) |k| {
                if (f.vreg_count >= MAX_TRACKED_VREGS - 32) {
                    f.blocks[0].insts[k] = .{ .op = .nop };
                    promotable[active_param_slots[k]] = false;
                } else {
                    const pv = f.vreg_count;
                    f.vreg_count += 1;
                    f.blocks[0].insts[k] = .{
                        .op = .load_local,
                        .dest = pv,
                        .slot = @intCast(active_param_slots[k]),
                    };
                }
            }
        }
    }

    // Compute IDF and place phis (track per-block phi insertion count before mutating blocks)
    //
    // Only slots whose phi set is complete may reach the insertion phase below:
    // renameBlock() reads `promotable[]`, so a rollback (capacity overflow on a
    // later slot) has to withdraw the slot's pending phis here, not just flip the
    // flag. Leaving an unrenamed, operand-less phi behind made every block that
    // read the slot see a vreg that is never defined.
    var placed: [MAX_BLOCKS_PER_FN][32]u16 = undefined;
    var placed_cnt: [MAX_BLOCKS_PER_FN]u8 = @splat(0);
    var pending: [MAX_BLOCKS_PER_FN][32]u16 = undefined;
    var phi_cnt: [MAX_BLOCKS_PER_FN]u8 = @splat(0);

    for (1..f.total_locals + 1) |s| {
        if (!promotable[s] or !slot_read[s]) continue;
        var has_phi: u128 = 0;
        var work: u128 = def_blocks[s];
        var ok = true;

        while (work != 0) {
            const b_idx: u7 = @intCast(@ctz(work));
            work &= ~(@as(u128, 1) << b_idx);
            var df_mask = cfg.df[b_idx];
            while (df_mask != 0) {
                const y: u7 = @intCast(@ctz(df_mask));
                df_mask &= ~(@as(u128, 1) << y);
                if (y == 0) continue; // never place phi in entry block B0
                if ((has_phi & (@as(u128, 1) << y)) == 0) {
                    has_phi |= (@as(u128, 1) << y);
                    if (phi_cnt[y] >= 32 or
                        @as(u32, f.blocks[y].inst_count) + phi_cnt[y] + 1 >= MAX_INSTS_PER_BLOCK or
                        f.vreg_count + 1 >= MAX_TRACKED_VREGS)
                    {
                        ok = false;
                        break;
                    }
                    pending[y][phi_cnt[y]] = @intCast(s);
                    phi_cnt[y] += 1;
                    if ((def_blocks[s] & (@as(u128, 1) << y)) == 0) {
                        work |= (@as(u128, 1) << y);
                    }
                }
            }
            if (!ok) break;
        }
        if (!ok) {
            // Drop this slot's pending phis; it stays memory resident.
            promotable[s] = false;
            for (0..f.block_count) |bi| {
                var k: u8 = 0;
                while (k < phi_cnt[bi]) {
                    if (pending[bi][k] == s) {
                        phi_cnt[bi] -= 1;
                        pending[bi][k] = pending[bi][phi_cnt[bi]];
                    } else {
                        k += 1;
                    }
                }
            }
            continue;
        }
        // This slot's phi set is complete: commit it.
        for (0..f.block_count) |bi| {
            for (0..phi_cnt[bi]) |k| {
                if (placed_cnt[bi] < placed[bi].len) {
                    placed[bi][placed_cnt[bi]] = pending[bi][k];
                    placed_cnt[bi] += 1;
                }
            }
            phi_cnt[bi] = 0;
        }
    }

    var any_promoted = false;
    for (1..f.total_locals + 1) |s| {
        if (promotable[s] and slot_read[s]) {
            any_promoted = true;
            break;
        }
    }
    if (!any_promoted) return false;

    // Insert pending .phi instructions at the start of each block
    for (1..f.block_count) |bi| {
        const pc = placed_cnt[bi];
        if (pc == 0) continue;
        var b = &f.blocks[bi];
        if (@as(u32, b.inst_count) + pc >= MAX_INSTS_PER_BLOCK or
            @as(u32, f.vreg_count) + pc >= MAX_TRACKED_VREGS) continue;
        var mi: usize = b.inst_count;
        while (mi > 0) {
            mi -= 1;
            b.insts[mi + pc] = b.insts[mi];
        }
        b.inst_count += pc;
        for (0..pc) |k| {
            const pv = f.vreg_count;
            f.vreg_count += 1;
            b.insts[k] = .{
                .op = .phi,
                .dest = pv,
                .slot = placed[bi][k], // temporarily tracks slot during renaming
                .arg_count = 0,
            };
        }
    }

    // Dominator-tree DFS SSA renaming
    var cur_def: [MAX_PROMOTED_SLOTS]u16 = @splat(0);
    var undo_buf: [2048]RenameUndoEntry = undefined;
    var undo_len: usize = 0;

    renameBlock(f, &cfg, 0, &promotable, &is_param, param_load_count, &cur_def, &undo_buf, &undo_len);

    // Clear temporary phi.slot metadata
    for (0..f.block_count) |bi| {
        for (0..f.blocks[bi].inst_count) |ii| {
            if (f.blocks[bi].insts[ii].op == .phi) f.blocks[bi].insts[ii].slot = 0;
        }
    }
    return true;
}

fn renameBlock(
    f: *IRFn,
    cfg: *const CFGInfo,
    bi: u16,
    promotable: *const [MAX_PROMOTED_SLOTS]bool,
    is_param: *const [MAX_PROMOTED_SLOTS]bool,
    param_load_count: u16,
    cur_def: *[MAX_PROMOTED_SLOTS]u16,
    undo_buf: *[2048]RenameUndoEntry,
    undo_len: *usize,
) void {
    const saved_undo = undo_len.*;
    const b = &f.blocks[bi];

    for (0..b.inst_count) |ii| {
        const inst = &b.insts[ii];
        if (inst.op == .phi) {
            const s = inst.slot;
            if (s > 0 and s < MAX_PROMOTED_SLOTS and promotable[s]) {
                if (undo_len.* < undo_buf.len) {
                    undo_buf[undo_len.*] = .{ .slot = s, .prev_vreg = cur_def[s] };
                    undo_len.* += 1;
                }
                cur_def[s] = inst.dest;
            }
        } else if (inst.op == .load_local) {
            const s = inst.slot;
            if (s > 0 and s < MAX_PROMOTED_SLOTS and promotable[s]) {
                // Keep entry parameter load_local instructions intact as the initial SSA def!
                if (bi == 0 and ii < param_load_count and is_param[s]) {
                    if (undo_len.* < undo_buf.len) {
                        undo_buf[undo_len.*] = .{ .slot = s, .prev_vreg = cur_def[s] };
                        undo_len.* += 1;
                    }
                    cur_def[s] = inst.dest;
                } else if (cur_def[s] != 0) {
                    inst.* = .{ .op = .copy, .dest = inst.dest, .src1 = cur_def[s] };
                } else {
                    inst.* = .{ .op = .const_int, .dest = inst.dest, .imm = 0 };
                }
            }
        } else if (inst.op == .store_local) {
            const s = inst.slot;
            if (s > 0 and s < MAX_PROMOTED_SLOTS and promotable[s]) {
                if (undo_len.* < undo_buf.len) {
                    undo_buf[undo_len.*] = .{ .slot = s, .prev_vreg = cur_def[s] };
                    undo_len.* += 1;
                }
                cur_def[s] = inst.src1;
                inst.* = .{ .op = .nop };
            }
        }
    }

    // Populate phi operands in successors
    var succs: [2]u16 = undefined;
    const sc = getSuccs(b, &succs);
    for (0..sc) |si| {
        const succ_bi = succs[si];
        if (succ_bi >= f.block_count) continue;
        const sb = &f.blocks[succ_bi];
        for (0..sb.inst_count) |pii| {
            var pinst = &sb.insts[pii];
            if (pinst.op != .phi) break;
            const ps = pinst.slot;
            if (ps > 0 and ps < MAX_PROMOTED_SLOTS and pinst.arg_count < 8) {
                // Avoid duplicate phi entry from same predecessor
                var dup = false;
                for (0..pinst.arg_count) |ek| {
                    if (pinst.phi_blocks[ek] == bi) {
                        dup = true;
                        break;
                    }
                }
                if (!dup) {
                    pinst.args[pinst.arg_count] = cur_def[ps]; // 0 means undefined/0 at runtime
                    pinst.phi_blocks[pinst.arg_count] = bi;
                    pinst.arg_count += 1;
                }
            }
        }
    }

    // Recurse on dominator-tree children
    for (0..cfg.dom_child_cnt[bi]) |ci| {
        const child = cfg.dom_children[bi][ci];
        renameBlock(f, cfg, child, promotable, is_param, param_load_count, cur_def, undo_buf, undo_len);
    }

    // Restore cur_def via undo log
    while (undo_len.* > saved_undo) {
        undo_len.* -= 1;
        const e = undo_buf[undo_len.*];
        cur_def[e.slot] = e.prev_vreg;
    }
}

fn hasAnyPhi(f: *const IRFn) bool {
    for (0..f.block_count) |bi| {
        if (f.blocks[bi].inst_count > 0 and f.blocks[bi].insts[0].op == .phi) return true;
    }
    return false;
}

/// True when `v` is already defined on entry to block `bi` (by an earlier
/// instruction of `bi`, or by a block that dominates it). Used to decide whether
/// a phi can be rewritten as a plain copy: the copy is only equivalent if the
/// value is live at that point on *every* path, which a phi guarantees for free.
fn definedBefore(f: *IRFn, bi: u16, ii: usize, v: u16) bool {
    const b = &f.blocks[bi];
    var k: usize = 0;
    while (k < ii) : (k += 1) {
        if (b.insts[k].dest == v) return true;
    }
    if (bi == 0) return false;
    // Cheap dominance test: walk up from every predecessor; if any path can reach
    // `bi` without passing a definition of v, the copy would read a stale value.
    // Conservatively answer "no" unless the definition is in a predecessor of
    // every incoming edge.
    var cfg: CFGInfo = undefined;
    buildCFGInfo(f, &cfg);
    var d: u16 = 0;
    while (d < f.block_count) : (d += 1) {
        if (d == bi) continue;
        var defines = false;
        for (f.blocks[d].insts[0..f.blocks[d].inst_count]) |inst| {
            if (inst.dest == v) {
                defines = true;
                break;
            }
        }
        if (defines and dominates(&cfg, d, bi)) return true;
    }
    return false;
}

fn simplifyTrivialPhis(f: *IRFn) bool {
    var changed = false;
    for (0..f.block_count) |bi| {
        const b = &f.blocks[bi];
        for (0..b.inst_count) |ii| {
            const inst = &b.insts[ii];
            if (inst.op != .phi) break;
            if (inst.arg_count == 0) {
                inst.* = .{ .op = .const_int, .dest = inst.dest, .imm = 0 };
                changed = true;
                continue;
            }
            var unique: ?u16 = null;
            var all_same = true;
            for (0..inst.arg_count) |ai| {
                const a = inst.args[ai];
                if (a == inst.dest) continue;
                if (unique == null) {
                    unique = a;
                } else if (unique.? != a) {
                    all_same = false;
                    break;
                }
            }
            if (all_same) {
                if (unique) |u| {
                    if (u == 0) {
                        inst.* = .{ .op = .const_int, .dest = inst.dest, .imm = 0 };
                    } else if (definedBefore(f, @intCast(bi), ii, u)) {
                        // Replacing a phi by a copy is only sound when the value is
                        // already live at the phi's position: a phi is defined on
                        // *every* incoming edge, a copy only where it is executed.
                        // Collapsing a phi whose operand is defined further down
                        // (or only on some path) turns a merge into a stale read.
                        inst.* = .{ .op = .copy, .dest = inst.dest, .src1 = u };
                    } else {
                        continue;
                    }
                } else {
                    inst.* = .{ .op = .const_int, .dest = inst.dest, .imm = 0 };
                }
                changed = true;
            }
        }
    }
    return changed;
}

fn isSimpleSpeculativeOp(op: IROp) bool {
    return switch (op) {
        .add, .sub, .mul, .bit_and, .bit_or, .bit_xor, .shl, .shr, .ushr, .neg, .copy, .const_int => true,
        else => false,
    };
}

/// Is `v` defined exactly once in this function, by a `const_int`? Returns the
/// constant through `out`.
///
/// Used by if-conversion to admit a shift only when its count is a compile-time
/// constant in range: the native backend lowers a non-constant shift as
/// `cmp count, 64` + `ud2` + `shl`, so speculatively executing one turns a
/// guarded `else` arm into a SIGILL. An out-of-range *constant* is equally
/// fatal, so the value has to be checked too, not just the shape.
fn constOfVreg(f: *IRFn, v: u16, out: *i64) bool {
    if (v == 0) return false;
    var found = false;
    for (f.blocks[0..f.block_count]) |*b| {
        for (b.insts[0..b.inst_count]) |*inst| {
            if (inst.dest != v) continue;
            if (inst.op != .const_int or found) return false;
            out.* = inst.imm;
            found = true;
        }
    }
    return found;
}

/// Can this instruction be executed on a path where it was not executed
/// before, without changing behaviour or trapping?
///
/// This is the gate for every speculative transformation in this file. `add`,
/// `sub`, `mul`, `and`, `or`, `xor`, `neg` and `copy` are total on i64. Shifts
/// are **not**: the backend traps on a count outside `[0, 64)`, so a shift is
/// admitted only when its count is a constant that is already in range.
fn isSimpleSpeculatableInst(f: *IRFn, inst: *const IRInst) bool {
    if (!isSimpleSpeculativeOp(inst.op)) return false;
    switch (inst.op) {
        .shl, .shr, .ushr => {
            var c: i64 = 0;
            if (!constOfVreg(f, inst.src2, &c)) return false;
            return c >= 0 and c < 64;
        },
        else => return true,
    }
}

fn isCmpOp(op: IROp) bool {
    return switch (op) {
        .cmp_eq, .cmp_ne, .cmp_lt, .cmp_le, .cmp_gt, .cmp_ge, .ucmp_lt, .ucmp_le, .ucmp_gt, .ucmp_ge => true,
        else => false,
    };
}

/// Fold a conditional branch whose condition every incoming edge already proved.
///
/// Value numbering makes this shape common at -O2. Two array reads indexed by
/// the same variable each get their own bounds check, and both checks compute
/// the same boolean:
///
///   B1: v11 = add i, HEAP_BASE          B1: v11 = add i, HEAP_BASE
///       v12 = ucmp_lt v11, LIMIT            v12 = ucmp_lt v11, LIMIT
///       cond_jump v12 ? B2 : B5             cond_jump v12 ? B2 : B5
///   B2: v16 = *(m + i*8)                B2: v16 = *(m + i*8)
///       v21 = add i, HEAP_BASE       ->     jump B3
///       v22 = ucmp_lt v21, LIMIT        B4: unreachable
///       cond_jump v22 ? B3 : B4
///   B3: v26 = *(k + i*8)                B3: v26 = *(k + i*8)
///
/// GVN sees that v22 is v12 and DCE drops the second compare, but the second
/// branch survives and now reads a vreg defined in another block. That is worse
/// than the -O1 shape it came from: codegen fuses `cmp` + `cond_jump` into one
/// jcc only when the branch is the compare's *last* use (kor/native.zig checks
/// `vreg_last_use[dest] == cur_pos + 1`), so a shared boolean cannot fuse. It is
/// materialised instead - setb + movzbq + mov - and then tested once per
/// consumer. Measured on the `s = s + m[i] * k[i]` inner loop of the NOEMA v3
/// HAIB kernels: 9 instructions for the check pair where 3 suffice, out of 36
/// instructions per multiply-accumulate.
///
/// B2 is only ever entered on the edge where v12 is true, and it does not
/// redefine v12, so its own branch can never take B4. Turning that branch into
/// `jump B3` preserves behaviour exactly - the first check still runs and still
/// traps on the same condition - and it leaves v12 with a single use, which lets
/// the existing fusion fire and the unreachable block be collected by the
/// simplifyCFG later in the same iteration.
///
/// Runs inside the SSA loop: a vreg has exactly one definition there, so "the
/// predecessor branched on v" and "this block reads v" are the same value. After
/// destructSSA that identity no longer holds and the fold would be unsound.
fn foldProvenCondJumps(f: *IRFn) bool {
    var changed = false;
    var bi: u16 = 0;
    while (bi < f.block_count) : (bi += 1) {
        const b = &f.blocks[bi];
        if (b.inst_count == 0) continue;
        const term = b.insts[b.inst_count - 1];
        if (term.op != .cond_jump or term.arg_count != 0) continue;
        const v = term.src1;
        if (v == 0) continue;
        if (term.target_block >= f.block_count or term.alt_block >= f.block_count) continue;
        if (term.target_block == term.alt_block) continue;

        // The condition has to survive the whole block unchanged: a redefinition
        // (including a phi at the top) means the branch reads a different value
        // than the one the incoming edges proved.
        var redefined = false;
        var ii: u16 = 0;
        while (ii + 1 < b.inst_count) : (ii += 1) {
            if (b.insts[ii].dest == v) {
                redefined = true;
                break;
            }
        }
        if (redefined) continue;

        // Every edge into this block must be a branch on `v` that lands here with
        // the same truth value. A plain jump proves nothing, and an edge that
        // branches here on some other condition proves nothing either, so one
        // such predecessor vetoes the fold.
        var polarity: i8 = 0; // 1 = v is true on entry, -1 = v is false on entry
        var saw_pred = false;
        var vetoed = false;
        var pi: u16 = 0;
        while (pi < f.block_count) : (pi += 1) {
            const p = &f.blocks[pi];
            if (p.inst_count == 0) continue;
            const pt = p.insts[p.inst_count - 1];
            const as_true = pt.op == .cond_jump and pt.target_block == bi;
            const as_false = pt.op == .cond_jump and pt.alt_block == bi;
            const as_jump = pt.op == .jump and pt.target_block == bi;
            if (!as_true and !as_false and !as_jump) continue; // not a predecessor
            saw_pred = true;
            if (as_jump or (as_true and as_false) or pt.src1 != v) {
                vetoed = true;
                break;
            }
            const cur: i8 = if (as_true) 1 else -1;
            if (polarity == 0) {
                polarity = cur;
            } else if (polarity != cur) {
                vetoed = true;
                break;
            }
        }
        if (vetoed or !saw_pred or polarity == 0) continue;

        const kept: u16 = if (polarity == 1) term.target_block else term.alt_block;
        const dropped: u16 = if (polarity == 1) term.alt_block else term.target_block;
        // Abandoning the edge must not strand a phi in the dropped block that
        // still lists this block among its incoming edges.
        if (blockHasPhis(&f.blocks[dropped])) continue;

        var nt = term;
        nt.op = .jump;
        nt.src1 = 0;
        nt.target_block = kept;
        nt.alt_block = 0;
        b.insts[b.inst_count - 1] = nt;
        changed = true;
    }
    return changed;
}

/// Move a compare down to sit immediately before its only consumer.
///
/// x86 sets flags as a side effect, so codegen can only turn `cmp` + `select`
/// into a single `cmov` (and `cmp` + `cond_jump` into a `jcc`) when the two are
/// adjacent. IRGen emits the compare where the source expression ended, which is
/// often *above* the arithmetic that the select's arms depend on, so a perfectly
/// fusable pair arrives with an instruction wedged between them:
///
///   v12 = cmp_ge v9, v11      v12 = cmp_ge v9, v11
///   v16 = sub v9, v11    ->   v16 = sub v9, v11
///   v32 = select v12 ? ...    v32 = select v12 ? ...
///
/// Without this, the compare materialises a 0/1 value (setcc + movzbq) and the
/// select becomes test + cmov. Moving the compare down is safe when its result
/// is `cond` itself (false == 0, so a `cond_jump` falls through on the same
/// cases) and every instruction being crossed does not read `cond`.
fn sinkCompareToConsumer(f: *IRFn) bool {
    var changed = false;
    var bi: u16 = 0;
    while (bi < f.block_count) : (bi += 1) {
        var b = &f.blocks[bi];
        var ii: u16 = 0;
        while (ii < b.inst_count) : (ii += 1) {
            const inst = b.insts[ii];
            if (!isCmpOp(inst.op) or inst.dest == 0) continue;

            // Count uses inside this block and locate the last one.
            var use_idx: i16 = -1;
            var uses: u16 = 0;
            var ji: u16 = ii + 1;
            while (ji < b.inst_count) : (ji += 1) {
                const other = b.insts[ji];
                if (other.op == .select or other.op == .cond_jump) {
                    if (!instReadsVreg(other, inst.dest)) continue;
                    uses += 1;
                    use_idx = @intCast(ji);
                    continue;
                }
                if (instReadsVreg(other, inst.dest)) {
                    uses = 2;
                    break;
                }
            }

            if (uses != 1 or use_idx < 0) continue;
            const target_i: u16 = @intCast(use_idx);
            if (target_i == ii + 1) continue; // already adjacent
            const consumer = b.insts[target_i];
            // Only a compare that is consumed purely as a condition can move:
            // `select`/`cond_jump` test it against zero, so reordering the
            // producing compare below other instructions cannot change the
            // value that is observed.
            const cond = consumer.src1;
            if (cond != inst.dest) continue;
            if (consumer.op == .cond_jump and consumer.arg_count == 0) {
                // cond_jump treats `cond` as a boolean; safe.
            } else if (consumer.op != .select) continue;

            // Every instruction between the compare and its consumer must be
            // unable to observe the compare result, and the compare must not
            // read anything those instructions redefine.
            var k: u16 = ii + 1;
            var ok = true;
            while (k < target_i) : (k += 1) {
                const mid = b.insts[k];
                if (instReadsVreg(mid, inst.dest)) {
                    ok = false;
                    break;
                }
                if (mid.dest != 0 and (mid.dest == inst.src1 or mid.dest == inst.src2 or mid.dest == inst.dest)) {
                    ok = false;
                    break;
                }
            }
            if (!ok) continue;

            // Shift [ii+1 .. target_i) up by one and drop the compare in front
            // of the consumer.
            var m: u16 = ii;
            while (m < target_i) : (m += 1) {
                b.insts[m] = b.insts[m + 1];
            }
            b.insts[target_i - 1] = inst;
            changed = true;
            // Re-examine the instruction now occupying `ii`.
        }
    }
    return changed;
}

// ════════════════════════════════════════════════════════════════════════════
// CORRELATED POW-2 ARITHMETIC + SHORT-CIRCUIT BOOL THREADING
//
// Three passes that remove work a generic optimizer leaves behind because it
// is visible only when a *branch condition* is read as a *fact* about a value:
//
//   foldPow2ModZeroTest      `x % 2^k` used only as a zero test  -> `x & (2^k-1)`
//   correlatedPow2DivToShift `div(x, 2^j)` under a proof that 2^j | x -> `shr(x, j)`
//   threadCondBoolDiamond    short-circuit and/or bool materialisation -> two jumps
//
// All three preserve semantics for every i64 input, including the negative and
// overflow cases where signed division by a power of two differs from a shift.
// None of them removes a bounds check, a division guard or any other safety
// check: each either replaces an operation with a cheaper one that provably
// computes the same value, or deletes a control-flow detour whose two edges
// keep exactly the destinations they had.
// ════════════════════════════════════════════════════════════════════════════

/// Value of `v` when `v` resolves, through unique definitions and `copy` hops,
/// to a single `const_int`. Null for anything ambiguous — including the
/// multiple definitions out-of-SSA destruction produces — so callers never act
/// on a guess.
fn optUniqueConst(f: *const IRFn, v: u16) ?i64 {
    var cur = v;
    var hops: u16 = 0;
    while (cur != 0 and hops < 16) : (hops += 1) {
        var n_def: usize = 0;
        var def: ?IRInst = null;
        for (0..f.block_count) |bi| {
            const b = &f.blocks[bi];
            for (0..b.inst_count) |ii| {
                if (b.insts[ii].dest != cur) continue;
                n_def += 1;
                def = b.insts[ii];
                if (n_def > 1) return null;
            }
        }
        const d = def orelse return null;
        if (d.op == .const_int) return d.imm;
        // Value numbering and copy propagation regularly re-express a constant
        // as a copy of the vreg that already holds it, so `copy` is followed
        // rather than treated as "not a constant". Each hop still demands a
        // unique definition, which is what keeps this exact.
        if (d.op == .copy) {
            cur = d.src1;
            continue;
        }
        return null;
    }
    return null;
}

/// True when `v` has exactly one definition in `f`.
fn optSingleDef(f: *const IRFn, v: u16) bool {
    if (v == 0) return false;
    var n: usize = 0;
    for (0..f.block_count) |bi| {
        const b = &f.blocks[bi];
        for (0..b.inst_count) |ii| {
            if (b.insts[ii].dest == v) n += 1;
            if (n > 1) return false;
        }
    }
    return n == 1;
}

/// True when every read of `v` sits in block `b0` or `b1`. Used to prove a
/// value dies together with the blocks that are about to become unreachable.
fn optUsesConfined(f: *const IRFn, v: u16, b0: u16, b1: u16) bool {
    if (v == 0) return true;
    for (0..f.block_count) |bi| {
        if (bi == b0 or bi == b1) continue;
        const b = &f.blocks[bi];
        for (0..b.inst_count) |ii| {
            if (instReadsVreg(b.insts[ii], v)) return false;
        }
    }
    return true;
}

/// Insert `dest = const val` at `pos` inside `b`, shifting the tail right, and
/// return its vreg. Reuses an identical constant already materialised earlier
/// in the same block, whose definition therefore still dominates `pos`.
fn optInsertConst(f: *IRFn, b: *IRBlock, pos: u16, val: i64) ?u16 {
    for (0..pos) |ii| {
        if (b.insts[ii].op == .const_int and b.insts[ii].imm == val and b.insts[ii].dest != 0) {
            return b.insts[ii].dest;
        }
    }
    if (b.inst_count + 1 > MAX_INSTS_PER_BLOCK) return null;
    if (f.vreg_count + 1 >= MAX_TRACKED_VREGS) return null;
    const v = f.vreg_count;
    f.vreg_count += 1;
    var k: u16 = b.inst_count;
    while (k > pos) : (k -= 1) {
        b.insts[k] = b.insts[k - 1];
    }
    b.insts[pos] = .{ .op = .const_int, .dest = v, .imm = val };
    b.inst_count += 1;
    return v;
}

/// Exponent of a positive power-of-two constant, else null. Rejects values
/// whose negation or shift count would not fit the i64 arithmetic below.
fn optPow2Exp(cv: i64) ?u8 {
    if (cv <= 1) return null;
    if (cv == std.math.minInt(i64)) return null;
    if ((cv & (cv - 1)) != 0) return null;
    const k = @ctz(@as(u64, @bitCast(cv)));
    if (k < 1 or k > 62) return null;
    return @intCast(k);
}

/// True when every read of the remainder `v` is a zero test: `v == 0`,
/// `v != 0`, or a boolean consumer (`cond_jump`, `select` condition,
/// `logic_not`) whose meaning is "is v zero?". Anything that reads the
/// remainder's *value* — including a comparison against a non-zero constant —
/// disqualifies the fold, because a signed truncating remainder carries the
/// dividend's sign while a bit mask never does.
fn optOnlyZeroTestUses(f: *const IRFn, v: u16) bool {
    if (v == 0) return false;
    var any_use = false;
    for (0..f.block_count) |bi| {
        const b = &f.blocks[bi];
        for (0..b.inst_count) |ii| {
            const u = b.insts[ii];
            if (u.dest == v) continue;
            const as_s1 = u.src1 == v;
            const as_s2 = u.src2 == v;
            if (instReadsVreg(u, v) and !as_s1 and !as_s2) return false; // used as an argument
            if (!as_s1 and !as_s2) continue;
            any_use = true;
            switch (u.op) {
                .cond_jump, .select, .logic_not => {
                    // These read src1 as a truth value; a value operand is not a test.
                    if (!as_s1 or as_s2) return false;
                },
                .cmp_eq, .cmp_ne => {
                    if (as_s1 == as_s2) return false; // both sides or neither
                    const other = if (as_s1) u.src2 else u.src1;
                    const oc = optUniqueConst(f, other) orelse return false;
                    if (oc != 0) return false;
                },
                else => return false,
            }
        }
    }
    return any_use;
}

/// `x % 2^k` whose result is only ever tested against zero becomes
/// `x & (2^k - 1)`.
///
/// Signed truncating remainder takes the sign of the dividend, so `x % 8` and
/// `x & 7` disagree for negative x (-3 % 8 is -3 while -3 & 7 is 5). The zero
/// test does not disagree: 2^k divides x exactly when x's low k bits are clear,
/// for every two's-complement i64, because divisibility by a power of two is a
/// property of the bit pattern and not of the sign. Restricting the fold to
/// zero tests is therefore exact for all inputs.
///
/// The payoff is large because the backends lower a signed remainder by a
/// constant into the full sign-correcting sequence (cqto / shr $63 / add / sar
/// / shl / sub — eight instructions), while `bit_and` against a constant that
/// feeds a zero comparison is already fused by the native code generator into a
/// single `test $imm, reg`.
fn foldPow2ModZeroTest(f: *IRFn) bool {
    var changed = false;
    for (0..f.block_count) |bi| {
        const b = &f.blocks[bi];
        var ii: u16 = 0;
        while (ii < b.inst_count) {
            const dest = b.insts[ii].dest;
            if (b.insts[ii].op != .mod or dest == 0) {
                ii += 1;
                continue;
            }
            const cv = optUniqueConst(f, b.insts[ii].src2) orelse {
                ii += 1;
                continue;
            };
            const k = optPow2Exp(cv) orelse {
                ii += 1;
                continue;
            };
            if (!optSingleDef(f, dest) or !optOnlyZeroTestUses(f, dest)) {
                ii += 1;
                continue;
            }
            const mask: i64 = (@as(i64, 1) << @as(u6, @intCast(k))) - 1;
            const mv = optInsertConst(f, b, ii, mask) orelse {
                ii += 1;
                continue;
            };
            // optInsertConst either reused an earlier constant (no shift, the
            // remainder is still at ii) or inserted one at ii (remainder at ii+1).
            const at: u16 = if (b.insts[ii].op == .mod and b.insts[ii].dest == dest) ii else ii + 1;
            if (at >= b.inst_count or b.insts[at].op != .mod or b.insts[at].dest != dest) {
                ii = at + 1;
                continue;
            }
            b.insts[at].op = .bit_and;
            b.insts[at].src2 = mv;
            changed = true;
            ii = at + 1;
        }
    }
    return changed;
}

const OptDivProof = struct {
    /// The dividend whose divisibility was established.
    x: u16,
    /// `2^k` divides x on the guarded edge.
    k: u8,
    /// Block and index of the instruction producing the tested mask.
    bi: u16,
    ii: u16,
};

/// Interpret `m == 0` as "x is divisible by 2^k" when `m` is `x & (2^k-1)` or
/// `x % 2^k`. Null for any other shape.
fn optMaskZeroProof(f: *const IRFn, m: u16) ?OptDivProof {
    if (m == 0) return null;
    for (0..f.block_count) |bi| {
        const b = &f.blocks[bi];
        for (0..b.inst_count) |ii| {
            const d = b.insts[ii];
            if (d.dest != m) continue;
            if (d.src1 == 0) return null;
            if (d.op == .bit_and) {
                const mv = optUniqueConst(f, d.src2) orelse return null;
                if (mv <= 0 or mv == std.math.maxInt(i64)) return null;
                const p: i64 = mv + 1;
                // mv must be exactly 2^k - 1: every low bit set, nothing above.
                if ((p & mv) != 0) return null;
                const k = optPow2Exp(p) orelse return null;
                return .{ .x = d.src1, .k = k, .bi = @intCast(bi), .ii = @intCast(ii) };
            }
            if (d.op == .mod) {
                const cv = optUniqueConst(f, d.src2) orelse return null;
                const k = optPow2Exp(cv) orelse return null;
                return .{ .x = d.src1, .k = k, .bi = @intCast(bi), .ii = @intCast(ii) };
            }
            return null;
        }
    }
    return null;
}

/// Rewrite `div(x, 2^j)` to `shr(x, j)` — and `mod(x, 2^j)` to the constant
/// zero — inside a block whose only incoming edge already proved `2^k | x`
/// with `j <= k`.
///
/// Truncating division and floor division (what an arithmetic right shift
/// computes) agree exactly on multiples of the divisor, so under the proof the
/// sign-correction sequence the backends emit for a signed constant division
/// (cqto / shr $63 / add / sar) collapses to a single `sar`, and the remainder
/// is statically zero. This is correlated-value propagation driven by the
/// branch condition instead of a range analysis, so it needs no lattice: the
/// guard is that the block has exactly one predecessor, that predecessor's
/// terminator selects it on the proving comparison, the mask is computed in
/// that same predecessor, and `x` is not redefined anywhere between the proof
/// and the use.
///
/// No check is lost. A division by a non-zero *constant* has no zero-divisor
/// trap to skip, the divisor is positive so there is no `minInt / -1` overflow
/// case, and the value computed is bit-identical to the correcting sequence's.
fn correlatedPow2DivToShift(f: *IRFn) bool {
    if (f.block_count == 0 or f.block_count > MAX_BLOCKS_PER_FN) return false;
    var pcnt: [MAX_BLOCKS_PER_FN]u16 = @splat(0);
    var pred0: [MAX_BLOCKS_PER_FN]u16 = @splat(0);
    for (0..f.block_count) |bi| {
        var succs: [2]u16 = undefined;
        const sc = getSuccs(&f.blocks[bi], &succs);
        for (0..sc) |si| {
            const s = succs[si];
            if (s >= f.block_count) continue;
            if (pcnt[s] == 0) pred0[s] = @intCast(bi);
            pcnt[s] += 1;
        }
    }

    var changed = false;
    for (0..f.block_count) |pbi| {
        const pb = &f.blocks[pbi];
        if (pb.inst_count < 2) continue;
        const pterm = pb.insts[pb.inst_count - 1];
        if (pterm.op != .cond_jump) continue;
        const c = pterm.src1;
        if (c == 0) continue;

        // Locate the definition of the tested condition inside this block.
        var cdef_idx: ?u16 = null;
        var ci: u16 = pb.inst_count;
        while (ci > 0) {
            ci -= 1;
            if (pb.insts[ci].dest == c) {
                cdef_idx = ci;
                break;
            }
        }

        var proof: ?OptDivProof = null;
        var proof_edge_true = false;
        if (cdef_idx) |cdi| {
            const cdef = pb.insts[cdi];
            if (cdef.op != .cmp_eq and cdef.op != .cmp_ne) continue;
            const s1_zero = (optUniqueConst(f, cdef.src1) orelse 1) == 0;
            const s2_zero = (optUniqueConst(f, cdef.src2) orelse 1) == 0;
            if (s1_zero == s2_zero) continue; // neither or both sides are zero
            const m = if (s1_zero) cdef.src2 else cdef.src1;
            proof = optMaskZeroProof(f, m);
            // cmp_eq: the mask is zero on the true edge. cmp_ne: on the false edge.
            proof_edge_true = cdef.op == .cmp_eq;
        } else {
            // The terminator tests the mask itself: zero on the false edge.
            proof = optMaskZeroProof(f, c);
            proof_edge_true = false;
        }
        const pf = proof orelse continue;
        // The mask must be produced in this block, so the value proven
        // divisible is the value the branch actually tested.
        if (pf.bi != pbi) continue;

        // x must survive from the proof to the branch untouched.
        var live = true;
        var q: u16 = pf.ii + 1;
        while (q + 1 < pb.inst_count) : (q += 1) {
            if (pb.insts[q].dest == pf.x) live = false;
        }
        if (!live) continue;

        const tbi: u16 = if (proof_edge_true) pterm.target_block else pterm.alt_block;
        if (tbi >= f.block_count or tbi == pbi) continue;
        if (pcnt[tbi] != 1 or pred0[tbi] != pbi) continue;

        const tb = &f.blocks[tbi];
        if (tb.inst_count == 0) continue;

        var jj: u16 = 0;
        while (jj + 1 < tb.inst_count) : (jj += 1) {
            const inst = tb.insts[jj];
            if (inst.dest == pf.x) break; // x redefined: the proof no longer applies
            if (inst.op != .div and inst.op != .mod) continue;
            if (inst.src1 != pf.x or inst.dest == 0) continue;
            const cv = optUniqueConst(f, inst.src2) orelse continue;
            const j = optPow2Exp(cv) orelse continue;
            if (j > pf.k) continue;
            if (inst.op == .mod) {
                tb.insts[jj] = .{ .op = .const_int, .dest = inst.dest, .imm = 0 };
                changed = true;
                continue;
            }
            const sv = optInsertConst(f, tb, jj, @as(i64, j)) orelse continue;
            const at: u16 = if (tb.insts[jj].op == .div and tb.insts[jj].src1 == pf.x) jj else jj + 1;
            if (at >= tb.inst_count or tb.insts[at].op != .div or tb.insts[at].src1 != pf.x) continue;
            tb.insts[at].op = .shr;
            tb.insts[at].src2 = sv;
            changed = true;
            jj = at;
        }
    }
    return changed;
}

/// Operand a block's last write to `v` produces, for the out-of-SSA shape
/// `v = copy u`. Null when the block never writes `v`.
fn optLastWriteOperand(b: *const IRBlock, v: u16) ?u16 {
    var k: u16 = b.inst_count;
    while (k > 0) {
        k -= 1;
        const inst = b.insts[k];
        if (inst.dest != v) continue;
        return switch (inst.op) {
            .copy, .const_int => inst.src1,
            else => v,
        };
    }
    return null;
}

/// Thread away the boolean a short-circuit `and` / `or` materialises.
///
/// Lowering `a and b` produces a diamond that stores the second condition in a
/// flag and then branches on that flag:
///
///     P: cond_jump c ? A : Z          A: v = <cmp>; jump M
///     Z: <const cv>;      jump M      M: f = phi(v, cv); cond_jump f ? X : Y
///
/// Deciding that costs a `setcc` / `movzbq` / `mov` / `jmp` on one arm, a
/// `xor` / `jmp` on the other, and a fresh `test` in M — around seven
/// instructions per evaluation, and they land in the loop header when the
/// condition is a loop test. When the diamond is private to P the flag never
/// has to exist:
///
///     P: cond_jump c ? A : (cv == 0 ? Y : X)
///     A: v = <cmp>; cond_jump v ? X : Y
///
/// Z and M become unreachable and simplifyCFG drops them. Both edges of M's
/// branch keep the destination they had, so no control flow changes — only the
/// detour disappears.
fn threadCondBoolDiamond(f: *IRFn) bool {
    if (f.block_count == 0 or f.block_count > MAX_BLOCKS_PER_FN) return false;

    var pcnt: [MAX_BLOCKS_PER_FN]u16 = @splat(0);
    var preds: [MAX_BLOCKS_PER_FN][4]u16 = undefined;
    for (0..f.block_count) |bi| {
        var succs: [2]u16 = undefined;
        const sc = getSuccs(&f.blocks[bi], &succs);
        for (0..sc) |si| {
            const s = succs[si];
            if (s >= f.block_count) continue;
            if (pcnt[s] < 4) {
                preds[s][pcnt[s]] = @intCast(bi);
                pcnt[s] += 1;
            } else {
                pcnt[s] = 99; // saturated: "many predecessors"
            }
        }
    }

    for (0..f.block_count) |pbi| {
        const pb = &f.blocks[pbi];
        if (pb.inst_count == 0) continue;
        const pterm = pb.insts[pb.inst_count - 1];
        if (pterm.op != .cond_jump) continue;
        const abi = pterm.target_block;
        const zbi = pterm.alt_block;
        if (abi == zbi or abi >= f.block_count or zbi >= f.block_count) continue;
        if (pcnt[abi] != 1 or pcnt[zbi] != 1) continue;
        if (preds[abi][0] != pbi or preds[zbi][0] != pbi) continue;

        const ab = &f.blocks[abi];
        const zb = &f.blocks[zbi];
        if (ab.inst_count == 0 or zb.inst_count == 0) continue;
        const aterm = ab.insts[ab.inst_count - 1];
        const zterm = zb.insts[zb.inst_count - 1];
        if (aterm.op != .jump or zterm.op != .jump) continue;
        if (aterm.target_block != zterm.target_block) continue;
        const mbi = aterm.target_block;
        if (mbi >= f.block_count or mbi == pbi or mbi == abi or mbi == zbi) continue;
        if (pcnt[mbi] != 2) continue;

        const mb = &f.blocks[mbi];
        if (mb.inst_count == 0) continue;
        const mterm = mb.insts[mb.inst_count - 1];
        if (mterm.op != .cond_jump) continue;
        const xbi = mterm.target_block;
        const ybi = mterm.alt_block;
        if (xbi == ybi or xbi >= f.block_count or ybi >= f.block_count) continue;
        // Keep the rewrite local: neither destination may be a block this
        // transform makes unreachable.
        if (xbi == abi or xbi == zbi or xbi == mbi) continue;
        if (ybi == abi or ybi == zbi or ybi == mbi) continue;

        // Resolve the value M branches on back through any copy chain to the
        // instruction inside M that actually produces it. Normalisation leaves
        // `phi` followed by `copy` followed by `cond_jump` here, so matching on
        // a fixed instruction count would miss the common shape.
        if (mterm.src1 == 0) continue;
        var cur: u16 = mterm.src1;
        var producer: ?IRInst = null;
        var hops: u16 = 0;
        while (cur != 0 and hops < 16) : (hops += 1) {
            var def: ?IRInst = null;
            for (0..mb.inst_count - 1) |ii| {
                if (mb.insts[ii].dest == cur) {
                    def = mb.insts[ii];
                    break;
                }
            }
            const d = def orelse break; // produced outside M
            if (d.op == .copy) {
                cur = d.src1;
                continue;
            }
            producer = d;
            break;
        }
        if (cur == 0) continue;

        var v_a: u16 = 0;
        var v_z: u16 = 0;
        if (producer) |pr| {
            if (pr.op != .phi or pr.arg_count != 2) continue;
            const ok_order = (pr.phi_blocks[0] == abi and pr.phi_blocks[1] == zbi) or
                (pr.phi_blocks[0] == zbi and pr.phi_blocks[1] == abi);
            if (!ok_order) continue;
            v_a = if (pr.phi_blocks[0] == abi) pr.args[0] else pr.args[1];
            v_z = if (pr.phi_blocks[0] == abi) pr.args[1] else pr.args[0];
        } else {
            // Out of SSA: both arms write the tested vreg directly.
            v_a = optLastWriteOperand(ab, cur) orelse continue;
            v_z = optLastWriteOperand(zb, cur) orelse continue;
        }
        if (v_a == 0 or v_z == 0) continue;

        const c_a = optUniqueConst(f, v_a);
        const c_z = optUniqueConst(f, v_z);
        // Exactly one arm must be a compile-time constant: that is what makes
        // M's branch decidable on the edge arriving from it.
        if ((c_a == null) == (c_z == null)) continue;
        const const_is_a = c_a != null;
        const cv = (c_a orelse c_z).?;
        const ev = if (const_is_a) v_z else v_a;
        const ebi: u16 = if (const_is_a) zbi else abi;
        const kbi: u16 = if (const_is_a) abi else zbi;
        if (ev == 0 or !optSingleDef(f, ev)) continue;

        // The expr arm's value must be produced inside it, so the new
        // terminator still reads a live definition.
        var defined_here = false;
        for (0..f.blocks[ebi].inst_count) |ii| {
            if (f.blocks[ebi].insts[ii].dest == ev) defined_here = true;
        }
        if (!defined_here) continue;

        // M disappears entirely, so every value it defines must die with it:
        // the merge phi, and any copy chain that carried it to the branch.
        var m_defs_ok = true;
        for (0..mb.inst_count) |ii| {
            if (mb.insts[ii].dest == 0) continue;
            if (!optUsesConfined(f, mb.insts[ii].dest, mbi, mbi)) m_defs_ok = false;
        }
        if (!m_defs_ok) continue;

        // The const arm dies: everything it *defines* must die with it, i.e. be
        // read only by itself or by M, and it must have no side effects. The
        // terminator is excluded — it is the `jump M` this transform redirects,
        // and in SSA form the arm often holds nothing else, so requiring it to
        // be a copy or a constant would reject the very shape the pass exists
        // for.
        var k_ok = true;
        const k_body = if (f.blocks[kbi].inst_count > 0) f.blocks[kbi].inst_count - 1 else 0;
        for (0..k_body) |ii| {
            const inst = f.blocks[kbi].insts[ii];
            // `nop` is the blank DCE leaves behind; it defines and reads
            // nothing, so it is as harmless here as a copy of a constant.
            if (inst.op != .const_int and inst.op != .copy and inst.op != .nop) {
                k_ok = false;
                break;
            }
            if (inst.dest != 0 and !optUsesConfined(f, inst.dest, kbi, mbi)) {
                k_ok = false;
                break;
            }
        }
        if (!k_ok) continue;

        // The destination the const arm always took now also receives P as a
        // predecessor, so it must not merge values with a phi naming M or K.
        const const_target: u16 = if (cv == 0) ybi else xbi;
        const remap_target: u16 = if (const_target == xbi) ybi else xbi;
        var phi_ok = true;
        for (0..f.blocks[const_target].inst_count) |ii| {
            const inst = f.blocks[const_target].insts[ii];
            if (inst.op != .phi) continue;
            for (0..@min(inst.arg_count, inst.phi_blocks.len)) |pi| {
                if (inst.phi_blocks[pi] == mbi or inst.phi_blocks[pi] == kbi) phi_ok = false;
            }
        }
        if (!phi_ok) continue;

        // The other destination keeps a single predecessor (the expr arm), so
        // phi entries naming M are re-attributed to that arm: every path from M
        // to it came through the expr arm anyway.
        for (0..f.blocks[remap_target].inst_count) |ii| {
            if (f.blocks[remap_target].insts[ii].op != .phi) continue;
            for (0..@min(f.blocks[remap_target].insts[ii].arg_count, f.blocks[remap_target].insts[ii].phi_blocks.len)) |pi| {
                if (f.blocks[remap_target].insts[ii].phi_blocks[pi] == mbi) {
                    f.blocks[remap_target].insts[ii].phi_blocks[pi] = ebi;
                }
            }
        }

        // Redirect P's edge to the const arm, and let the expr arm decide M's
        // branch itself.
        if (const_is_a) {
            pb.insts[pb.inst_count - 1].target_block = const_target;
            pb.insts[pb.inst_count - 1].alt_block = zbi;
        } else {
            pb.insts[pb.inst_count - 1].target_block = abi;
            pb.insts[pb.inst_count - 1].alt_block = const_target;
        }
        f.blocks[ebi].insts[f.blocks[ebi].inst_count - 1] = .{
            .op = .cond_jump,
            .src1 = ev,
            .target_block = xbi,
            .alt_block = ybi,
        };
        // Predecessor facts changed; the caller re-runs the pass to a fixpoint.
        return true;
    }
    return false;
}

/// `threadCondBoolDiamond` rewrites one site per call because each rewrite
/// invalidates the predecessor counts it reasoned from. Drive it to a fixpoint;
/// the bound is well above the number of short-circuit operators any real
/// function carries and keeps a malformed CFG from spinning.
fn threadCondBoolDiamondFixpoint(f: *IRFn) bool {
    var changed = false;
    var guard: u32 = 0;
    while (guard < 64) : (guard += 1) {
        if (!threadCondBoolDiamond(f)) break;
        changed = true;
    }
    return changed;
}

/// How many variables one converted diamond may assign. Beyond that the cmov
/// chain costs more code than the branch it replaces saves.
const DIAMOND_MAX_COPIES: usize = 4;

/// Post-SSA diamond of copies -> a chain of selects.
///
/// destructSSA lowers a phi whose incoming edges are a conditional's two arms
/// into exactly this shape, and it is the shape an `if` that assigns more than
/// one variable ends up with:
///
///     C: cv = cmp_lt a, b            C: cv = cmp_lt a, b
///        cond_jump cv ? T : E           v245 = select cv ? v241 : v239
///     T: v245 = copy v241      ->       v246 = select cv ? v244 : v240
///        v246 = copy v244               jump M
///        jump M
///     E: v245 = copy v239
///        v246 = copy v240
///        jump M
///
/// The copies are cheap; the branch is not. A condition that depends on the
/// data - `if ad < best_d`, the inner test of k-means, `if x < min` in any
/// reduction - is true about as often as it is false and has no pattern the
/// predictor can learn, so it costs a flushed pipeline every few iterations.
/// Selects let codegen fuse the compare into a cmov chain, which never
/// mispredicts, and both arms were already side-effect free (they are copies).
///
/// This runs after destructSSA because that is where the shape appears; the
/// SSA-level ifConversion above cannot see it, and by the time the loop has
/// been rotated into its final form the phi it would have matched is gone.
fn diamondCopiesToSelect(f: *IRFn) bool {
    var in_deg: [MAX_BLOCKS_PER_FN]u16 = @splat(0);
    for (0..f.block_count) |bi| {
        var succs: [2]u16 = .{ 0, 0 };
        const ns = getSuccs(&f.blocks[bi], &succs);
        for (succs[0..ns]) |sc| {
            if (sc < f.block_count) in_deg[sc] += 1;
        }
    }

    var use_cnt: [MAX_TRACKED_VREGS]u16 = @splat(0);
    for (0..f.block_count) |bi| {
        const b = &f.blocks[bi];
        for (0..b.inst_count) |ii| {
            const it = b.insts[ii];
            if (it.src1 > 0 and it.src1 < MAX_TRACKED_VREGS) use_cnt[it.src1] +|= 1;
            if (it.src2 > 0 and it.src2 < MAX_TRACKED_VREGS) use_cnt[it.src2] +|= 1;
            for (0..@min(it.arg_count, it.args.len)) |ai| {
                if (it.args[ai] > 0 and it.args[ai] < MAX_TRACKED_VREGS) use_cnt[it.args[ai]] +|= 1;
            }
        }
    }

    var changed = false;
    for (0..f.block_count) |bi| {
        const c = &f.blocks[bi];
        if (c.inst_count == 0) continue;
        const term = c.insts[c.inst_count - 1];
        if (term.op != .cond_jump) continue;
        const cv = term.src1;
        if (cv == 0) continue;
        const t = term.target_block;
        const e = term.alt_block;
        if (t == e or t == bi or e == bi) continue;
        if (t >= f.block_count or e >= f.block_count) continue;
        // Only C reaches an arm, so an arm's copies run exactly when C branches
        // that way - the same condition the selects will read.
        if (in_deg[t] != 1 or in_deg[e] != 1) continue;

        const bt = &f.blocks[t];
        const be = &f.blocks[e];
        const n = bt.inst_count;
        if (n < 2 or n != be.inst_count or n - 1 > DIAMOND_MAX_COPIES) continue;

        // Both arms: the same destinations, in the same order, assigned by
        // copies, then one jump to one merge block.
        var ok = true;
        for (0..n - 1) |k| {
            const it = bt.insts[k];
            const ie = be.insts[k];
            if (it.op != .copy or ie.op != .copy) {
                ok = false;
                break;
            }
            if (it.dest == 0 or it.dest != ie.dest) {
                ok = false;
                break;
            }
            if (it.src1 == 0 or ie.src1 == 0) {
                ok = false;
                break;
            }
        }
        if (!ok) continue;
        const jt = bt.insts[n - 1];
        const je = be.insts[n - 1];
        if (jt.op != .jump or je.op != .jump) continue;
        if (jt.target_block != je.target_block) continue;
        const m = jt.target_block;
        if (m >= f.block_count or m == bi or m == t or m == e) continue;
        // The merge is reached only through the arms. With a third predecessor
        // the selects would assign on a path where the copies never ran.
        if (in_deg[m] != 2) continue;

        // Where each select should write. The arms assign temporaries that the
        // merge block immediately copies into the real variables:
        //
        //     T: v245 = copy v241        C: v239 = select cv ? v241 : v239
        //        jump M            ->       v240 = select cv ? v244 : v240
        //     M: v239 = copy v245         jump M
        //        v240 = copy v246
        //
        // Writing the selects straight into v239/v240 removes both copies, and
        // that matters for more than the two instructions: the temporaries are
        // short-lived, so the allocator gives them whatever is free - often a
        // scratch register, with a spill for the variable behind it - while the
        // variables themselves hold the register they have had all loop. A cmov
        // that writes the variable's own register is one instruction; one that
        // writes a scratch is a move, a cmov, a store and a reload.
        var dests: [DIAMOND_MAX_COPIES]u16 = undefined;
        var copy_at: [DIAMOND_MAX_COPIES]u16 = undefined;
        var merge_copies = m < f.block_count;
        if (merge_copies) {
            const mb0 = &f.blocks[m];
            for (0..n - 1) |k| {
                const arm_d = bt.insts[k].dest;
                // The temporary may only feed that one copy, or dropping the
                // copy would leave another reader without a definition.
                if (arm_d >= MAX_TRACKED_VREGS or use_cnt[arm_d] != 1) {
                    merge_copies = false;
                    break;
                }
                var found: u32 = 0xFFFF;
                for (0..mb0.inst_count) |q| {
                    const mq = mb0.insts[q];
                    if (mq.op == .copy and mq.src1 == arm_d and mq.dest != 0) {
                        found = @intCast(q);
                        break;
                    }
                }
                if (found == 0xFFFF) {
                    merge_copies = false;
                    break;
                }
                copy_at[k] = @intCast(found);
                dests[k] = mb0.insts[found].dest;
                for (0..k) |j| {
                    if (dests[j] == dests[k] or bt.insts[j].dest == arm_d) {
                        merge_copies = false;
                        break;
                    }
                }
                if (!merge_copies) break;
            }
        }
        if (merge_copies) {
            // Nothing in the merge may read a variable before the copy that
            // assigns it: hoisting that assignment into C would show it a value
            // the copied form had not produced yet.
            const mb1 = &f.blocks[m];
            for (0..n - 1) |k| {
                for (0..copy_at[k]) |q| {
                    if (instReadsVreg(mb1.insts[q], dests[k])) {
                        merge_copies = false;
                        break;
                    }
                }
                if (!merge_copies) break;
            }
        }
        if (!merge_copies) {
            for (0..n - 1) |k| dests[k] = bt.insts[k].dest;
        }

        // A select reads pre-diamond values, so it may read its own destination
        // (`best = select c ? i : best`) but never one an earlier select has
        // already rewritten - the copied form would still have been reading the
        // old one at that point. Reading the condition is likewise out.
        for (0..n - 1) |k| {
            const srcs = [2]u16{ bt.insts[k].src1, be.insts[k].src1 };
            for (srcs) |sv| {
                if (sv == cv) {
                    ok = false;
                    break;
                }
                for (dests[0..k]) |earlier| {
                    if (sv == earlier) {
                        ok = false;
                        break;
                    }
                }
                if (!ok) break;
            }
            if (!ok) break;
        }
        if (!ok) continue;
        if (c.inst_count - 1 + n >= MAX_INSTS_PER_BLOCK) continue;

        c.inst_count -= 1; // drop the cond_jump
        for (0..n - 1) |k| {
            var sel = IRInst{
                .op = .select,
                .dest = dests[k],
                .src1 = cv,
                .src2 = bt.insts[k].src1, // the true arm
            };
            sel.arg_count = 1;
            sel.args[0] = be.insts[k].src1; // the false arm
            c.insts[c.inst_count] = sel;
            c.inst_count += 1;
        }
        c.insts[c.inst_count] = .{ .op = .jump, .target_block = m };
        c.inst_count += 1;
        bt.inst_count = 0;
        be.inst_count = 0;
        if (merge_copies) {
            const mb = &f.blocks[m];
            var w: u16 = 0;
            for (0..mb.inst_count) |q| {
                var dropped = false;
                for (0..n - 1) |k| {
                    if (copy_at[k] == q) {
                        dropped = true;
                        break;
                    }
                }
                if (dropped) continue;
                mb.insts[w] = mb.insts[q];
                w += 1;
            }
            mb.inst_count = w;
        }
        changed = true;
    }
    return changed;
}

fn ifConversion(f: *IRFn) bool {
    var in_deg: [MAX_BLOCKS_PER_FN]u16 = @splat(0);
    for (0..f.block_count) |bi| {
        const blk = &f.blocks[bi];
        if (blk.inst_count == 0) continue;
        const term = blk.insts[blk.inst_count - 1];
        if (term.op == .jump) {
            if (term.target_block < f.block_count) in_deg[term.target_block] += 1;
        } else if (term.op == .cond_jump) {
            if (term.target_block < f.block_count) in_deg[term.target_block] += 1;
            if (term.alt_block < f.block_count) in_deg[term.alt_block] += 1;
        }
    }

    var changed = false;
    for (0..f.block_count) |bi| {
        var b_cond = &f.blocks[bi];
        if (b_cond.inst_count == 0) continue;
        const term = b_cond.insts[b_cond.inst_count - 1];
        if (term.op != .cond_jump) continue;
        const b_then_idx = term.target_block;
        const b_else_idx = term.alt_block;
        if (b_then_idx == b_else_idx or b_then_idx == bi or b_else_idx == bi) continue;
        if (b_then_idx >= f.block_count or b_else_idx >= f.block_count) continue;
        if (in_deg[b_then_idx] != 1 or in_deg[b_else_idx] != 1) continue;

        const b_then = &f.blocks[b_then_idx];
        const b_else = &f.blocks[b_else_idx];
        if (b_then.inst_count == 0 or b_else.inst_count == 0) continue;
        // Budget for turning a branch into a select. If-conversion runs both
        // arms, so it pays only when the arms are cheap. Keep a conservative
        // bound on code growth while admitting moderately sized, total arithmetic
        // diamonds; all moved instructions still pass the trap/side-effect gate
        // below. This trades a small amount of extra arithmetic for avoiding a
        // potentially mispredicted branch, and is validated against branchy
        // workloads rather than assumed profitable for every source-level `if`.
        const then_body_n = b_then.inst_count - 1;
        const else_body_n = b_else.inst_count - 1;
        if (then_body_n > 6 or else_body_n > 6) continue;
        if (then_body_n + else_body_n > 10) continue;

        const term_then = b_then.insts[b_then.inst_count - 1];
        const term_else = b_else.insts[b_else.inst_count - 1];
        if (term_then.op != .jump or term_else.op != .jump) continue;
        if (term_then.target_block != term_else.target_block) continue;
        const b_merge_idx = term_then.target_block;
        if (b_merge_idx >= f.block_count or b_merge_idx == bi) continue;

        var safe = true;
        for (0..b_then.inst_count - 1) |ii| {
            if (!isSimpleSpeculatableInst(f, &b_then.insts[ii])) {
                safe = false;
                break;
            }
        }
        if (!safe) continue;
        for (0..b_else.inst_count - 1) |ii| {
            if (!isSimpleSpeculatableInst(f, &b_else.insts[ii])) {
                safe = false;
                break;
            }
        }
        if (!safe) continue;

        const b_merge = &f.blocks[b_merge_idx];
        var phi_count: usize = 0;
        var valid_phis = true;
        for (0..b_merge.inst_count) |ii| {
            const minst = b_merge.insts[ii];
            if (minst.op != .phi) break;
            if (minst.arg_count != 2) {
                valid_phis = false;
                break;
            }
            const p0_b = minst.phi_blocks[0];
            const p1_b = minst.phi_blocks[1];
            if (!((p0_b == b_then_idx and p1_b == b_else_idx) or (p0_b == b_else_idx and p1_b == b_then_idx))) {
                valid_phis = false;
                break;
            }
            phi_count += 1;
        }
        if (!valid_phis or phi_count == 0) continue;

        const needed = (b_then.inst_count - 1) + (b_else.inst_count - 1) + phi_count + 1;
        if (b_cond.inst_count - 1 + needed >= MAX_INSTS_PER_BLOCK) continue;

        // Find insertion position so compare instructions stay adjacent to select.
        // Moving the branch bodies *above* a producer instruction (cmp, or the
        // bit_and feeding it) is only legal when none of the moved instructions
        // read what that producer defines — otherwise the bodies would use a
        // vreg before it is defined in the merged block. This actually fired on
        // `int_to_hex`: the bodies computed `digit + 48` / `digit + 87` while
        // `digit = value & 15` sat in the tail, producing a use-before-def that
        // silently evaluated against a stale/zero register (caught by the IR
        // verifier's must-reach dataflow check).
        const then_body = b_then.insts[0 .. b_then.inst_count - 1];
        const else_body = b_else.insts[0 .. b_else.inst_count - 1];
        const tailDestReadByBody = struct {
            fn check(inst: IRInst, moved_a: []const IRInst, moved_b: []const IRInst) bool {
                if (inst.dest == 0) return false;
                for (moved_a) |mi_inst| {
                    if (instReadsVreg(mi_inst, inst.dest)) return true;
                }
                for (moved_b) |mi_inst| {
                    if (instReadsVreg(mi_inst, inst.dest)) return true;
                }
                return false;
            }
        }.check;
        var insert_pos: usize = b_cond.inst_count - 1;
        if (insert_pos >= 1 and b_cond.insts[insert_pos - 1].dest == term.src1 and isCmpOp(b_cond.insts[insert_pos - 1].op) and
            !tailDestReadByBody(b_cond.insts[insert_pos - 1], then_body, else_body))
        {
            insert_pos -= 1;
            if (insert_pos >= 1 and b_cond.insts[insert_pos - 1].dest == b_cond.insts[insert_pos].src1 and b_cond.insts[insert_pos - 1].op == .bit_and and
                !tailDestReadByBody(b_cond.insts[insert_pos - 1], then_body, else_body))
            {
                insert_pos -= 1;
            }
        }

        // Save tail instructions from insert_pos to end of b_cond (excluding cond_jump)
        var tail_insts: [16]IRInst = undefined;
        const tail_count = (b_cond.inst_count - 1) - insert_pos;
        if (tail_count > 16) continue;
        for (0..tail_count) |ti| {
            tail_insts[ti] = b_cond.insts[insert_pos + ti];
        }

        b_cond.inst_count = @intCast(insert_pos);

        // Move instructions from B_then and B_else before the compare
        for (0..b_then.inst_count - 1) |ii| {
            b_cond.insts[b_cond.inst_count] = b_then.insts[ii];
            b_cond.inst_count += 1;
        }

        for (0..b_else.inst_count - 1) |ii| {
            b_cond.insts[b_cond.inst_count] = b_else.insts[ii];
            b_cond.inst_count += 1;
        }

        // Restore tail (compare) instructions right before select
        for (0..tail_count) |ti| {
            b_cond.insts[b_cond.inst_count] = tail_insts[ti];
            b_cond.inst_count += 1;
        }

        for (0..phi_count) |ii| {
            const minst = b_merge.insts[ii];
            const p0_b = minst.phi_blocks[0];
            const true_v = if (p0_b == b_then_idx) minst.args[0] else minst.args[1];
            const false_v = if (p0_b == b_then_idx) minst.args[1] else minst.args[0];

            var sel_inst = IRInst{
                .op = .select,
                .dest = minst.dest,
                .src1 = term.src1,
                .src2 = true_v,
            };
            sel_inst.arg_count = 1;
            sel_inst.args[0] = false_v;
            b_cond.insts[b_cond.inst_count] = sel_inst;
            b_cond.inst_count += 1;
        }

        b_cond.insts[b_cond.inst_count] = .{ .op = .jump, .target_block = b_merge_idx };
        b_cond.inst_count += 1;

        var mi: u16 = 0;
        while (mi + phi_count < b_merge.inst_count) : (mi += 1) {
            b_merge.insts[mi] = b_merge.insts[mi + phi_count];
        }
        b_merge.inst_count -= @intCast(phi_count);

        b_then.inst_count = 0;
        b_else.inst_count = 0;

        changed = true;
    }
    return changed;
}

fn isCallToFn(module: *const IRModule, inst: IRInst, fi: u32) bool {
    if (inst.op != .call) return false;
    if (inst.callee_fn_idx >= 0 and @as(u32, @intCast(inst.callee_fn_idx)) == fi) return true;
    const f = &module.fns[fi];
    const s_callee = module.sourceFor(inst.fn_source_id, "");
    const s_decl = module.sourceFor(f.source_id, "");
    if (inst.fn_name_start + inst.fn_name_len <= s_callee.len and f.name_start + f.name_len <= s_decl.len) {
        const name_callee = s_callee[inst.fn_name_start..][0..inst.fn_name_len];
        const name_decl = s_decl[f.name_start..][0..f.name_len];
        return std.mem.eql(u8, name_callee, name_decl);
    }
    return false;
}

fn selfTailCallOpt(module: *IRModule, fi: u32) bool {
    var f = &module.fns[fi];
    if (f.param_count == 0 or f.param_count > 6 or f.block_count < 2 or f.block_count + 1 >= MAX_BLOCKS_PER_FN) return false;
    for (0..f.param_count) |pi| {
        if (f.param_slots[pi] == 0 or f.param_slots[pi] >= MAX_PROMOTED_SLOTS) return false;
        if (f.param_slots[pi] < f.local_addr_taken.len and f.local_addr_taken[f.param_slots[pi]]) return false;
    }

    const b0 = &f.blocks[0];
    // Check if B0 ends with cond_jump
    if (b0.inst_count < 2) return false;
    const b0_term = b0.insts[b0.inst_count - 1];
    if (b0_term.op != .cond_jump) return false;

    // Check if there is a self tail-call
    var has_tail_call = false;
    for (0..f.block_count) |bi| {
        const b = &f.blocks[bi];
        if (b.inst_count < 2) continue;
        for (0..b.inst_count - 1) |ii| {
            const inst = b.insts[ii];
            const next_inst = b.insts[ii + 1];
            if (inst.op == .call and next_inst.op == .ret and
                (next_inst.src1 == inst.dest or next_inst.src1 == 0) and
                inst.arg_count == f.param_count and
                isCallToFn(module, inst, fi))
            {
                has_tail_call = true;
                break;
            }
        }
        if (has_tail_call) break;
    }
    if (!has_tail_call) return false;

    // Allocate b_hdr to hold the loop header (all instructions of B0)
    const b_hdr_idx = f.block_count;
    f.block_count += 1;
    f.blocks[b_hdr_idx] = IRBlock{ .label = b_hdr_idx, .inst_count = 0 };
    var b_hdr = &f.blocks[b_hdr_idx];

    // Move all instructions of B0 into b_hdr
    b_hdr.inst_count = b0.inst_count;
    for (0..b0.inst_count) |ii| {
        b_hdr.insts[ii] = b0.insts[ii];
    }

    // B0 now ends with unconditional jump to b_hdr
    var b0_mut = &f.blocks[0];
    b0_mut.insts[0] = .{
        .op = .jump,
        .target_block = b_hdr_idx,
    };
    b0_mut.inst_count = 1;

    // Rewrite tail calls to store args to param slots and jump to b_hdr
    const n = f.param_count;
    for (0..b_hdr_idx) |bi| {
        var b = &f.blocks[bi];
        if (b.inst_count < 2) continue;
        var ii: usize = 0;
        while (ii < b.inst_count - 1) : (ii += 1) {
            const inst = b.insts[ii];
            const next_inst = b.insts[ii + 1];
            if (inst.op == .call and next_inst.op == .ret and
                (next_inst.src1 == inst.dest or next_inst.src1 == 0) and
                inst.arg_count == f.param_count and
                isCallToFn(module, inst, fi))
            {
                if (ii + n * 2 + 1 > b.insts.len or f.vreg_count + n >= MAX_TRACKED_VREGS) break;
                const tmp_base = f.vreg_count;
                f.vreg_count += @intCast(n);
                for (0..n) |pi| {
                    b.insts[ii + pi] = .{
                        .op = .copy,
                        .dest = @intCast(tmp_base + pi),
                        .src1 = inst.args[pi],
                    };
                }
                for (0..n) |pi| {
                    b.insts[ii + n + pi] = .{
                        .op = .store_local,
                        .slot = @intCast(f.param_slots[pi]),
                        .src1 = @intCast(tmp_base + pi),
                    };
                }
                b.insts[ii + n * 2] = .{
                    .op = .jump,
                    .target_block = b_hdr_idx,
                };
                b.inst_count = @intCast(ii + n * 2 + 1);
                break;
            }
        }
    }
    return true;
}

fn associativeTailRecursionOpt(module: *IRModule, fi: u32) bool {
    var f = &module.fns[fi];
    if (f.param_count != 1 or f.block_count != 3) return false;
    if (f.block_count + 1 >= MAX_BLOCKS_PER_FN or f.vreg_count + 8 >= MAX_TRACKED_VREGS) return false;

    // Check B0: cond_jump to B_base and B_rec
    const b0 = &f.blocks[0];
    if (b0.inst_count < 2) return false;
    const term0 = b0.insts[b0.inst_count - 1];
    if (term0.op != .cond_jump) return false;

    const b_target = term0.target_block;
    const b_alt = term0.alt_block;
    if (b_target >= f.block_count or b_alt >= f.block_count) return false;

    var b_base_idx: u16 = 0xFFFF;
    var b_rec_idx: u16 = 0xFFFF;
    if (f.blocks[b_target].inst_count > 0 and f.blocks[b_target].insts[f.blocks[b_target].inst_count - 1].op == .ret) {
        if (f.blocks[b_alt].inst_count > 0 and f.blocks[b_alt].insts[f.blocks[b_alt].inst_count - 1].op == .ret) {
            b_base_idx = b_target;
            b_rec_idx = b_alt;
        }
    }
    if (b_base_idx == 0xFFFF) return false;

    var param_v: u16 = 0;
    for (0..b0.inst_count) |ii| {
        if (b0.insts[ii].op == .load_local and b0.insts[ii].slot == f.param_slots[0]) {
            param_v = b0.insts[ii].dest;
            break;
        }
    }
    if (param_v == 0) return false;

    const b_base = &f.blocks[b_base_idx];
    const b_rec = &f.blocks[b_rec_idx];

    // Base block returns param_v (possibly through copies)
    const base_ret = b_base.insts[b_base.inst_count - 1];
    if (base_ret.op != .ret) return false;
    var ret_val = base_ret.src1;
    for (0..b_base.inst_count) |ii| {
        if (b_base.insts[ii].op == .copy and b_base.insts[ii].dest == ret_val) {
            ret_val = b_base.insts[ii].src1;
        }
    }
    if (ret_val != param_v) return false;

    // Check B_rec: look for two self-calls, an add of their results, and ret
    var c1_idx: ?usize = null;
    var c2_idx: ?usize = null;
    for (0..b_rec.inst_count - 1) |ii| {
        const inst = b_rec.insts[ii];
        if (inst.op == .call and isCallToFn(module, inst, fi) and inst.arg_count == 1) {
            if (c1_idx == null) {
                c1_idx = ii;
            } else if (c2_idx == null) {
                c2_idx = ii;
            }
        }
    }
    if (c1_idx == null or c2_idx == null) return false;

    const c1 = b_rec.insts[c1_idx.?];
    const c2 = b_rec.insts[c2_idx.?];
    const ret_inst = b_rec.insts[b_rec.inst_count - 1];
    if (ret_inst.op != .ret) return false;

    var add_idx: ?usize = null;
    for (0..b_rec.inst_count - 1) |ii| {
        const inst = b_rec.insts[ii];
        if (inst.op == .add and
            ((inst.src1 == c1.dest and inst.src2 == c2.dest) or (inst.src1 == c2.dest and inst.src2 == c1.dest)) and
            inst.dest == ret_inst.src1)
        {
            add_idx = ii;
            break;
        }
    }
    if (add_idx == null) return false;

    if (f.block_count + 2 >= MAX_BLOCKS_PER_FN or f.vreg_count + 8 >= MAX_TRACKED_VREGS) return false;

    // Allocate loop header block and loop exit block
    const b_loop_idx = f.block_count;
    const b_exit_idx = f.block_count + 1;
    f.block_count += 2;
    f.blocks[b_loop_idx] = IRBlock{ .label = b_loop_idx, .inst_count = 0 };
    f.blocks[b_exit_idx] = IRBlock{ .label = b_exit_idx, .inst_count = 0 };
    var b_loop = &f.blocks[b_loop_idx];
    var b_exit = &f.blocks[b_exit_idx];

    const acc_v = f.vreg_count;
    const cmp_v = f.vreg_count + 1;
    const exit_res_v = f.vreg_count + 2;
    const const_one_v = f.vreg_count + 3;
    f.vreg_count += 4;

    // Track any copy aliases of param_v in b_rec
    var is_param_alias: [MAX_TRACKED_VREGS]bool = @splat(false);
    is_param_alias[param_v] = true;
    for (0..b_rec.inst_count) |ii| {
        if (b_rec.insts[ii].op == .copy and is_param_alias[b_rec.insts[ii].src1] and b_rec.insts[ii].dest < MAX_TRACKED_VREGS) {
            is_param_alias[b_rec.insts[ii].dest] = true;
        }
    }

    // Populate b_loop: call 1, accumulator update, decrement param_v by 2, compare and branch
    b_loop.inst_count = 0;
    for (0..c2_idx.?) |ii| {
        var inst = b_rec.insts[ii];
        if (inst.op == .copy and is_param_alias[inst.dest]) continue;
        if (inst.src1 < MAX_TRACKED_VREGS and is_param_alias[inst.src1]) inst.src1 = param_v;
        if (inst.src2 < MAX_TRACKED_VREGS and is_param_alias[inst.src2]) inst.src2 = param_v;
        if (inst.dest == c2.args[0]) inst.dest = param_v;
        b_loop.insts[b_loop.inst_count] = inst;
        b_loop.inst_count += 1;
    }

    b_loop.insts[b_loop.inst_count] = .{ .op = .add, .dest = acc_v, .src1 = acc_v, .src2 = c1.dest };
    b_loop.inst_count += 1;
    b_loop.insts[b_loop.inst_count] = .{ .op = .const_int, .dest = const_one_v, .imm = 1 };
    b_loop.inst_count += 1;
    b_loop.insts[b_loop.inst_count] = .{ .op = .cmp_le, .dest = cmp_v, .src1 = param_v, .src2 = const_one_v };
    b_loop.inst_count += 1;
    b_loop.insts[b_loop.inst_count] = .{ .op = .cond_jump, .src1 = cmp_v, .target_block = b_exit_idx, .alt_block = b_loop_idx };
    b_loop.inst_count += 1;

    // Rewrite b_rec: init acc=0, jump b_loop
    b_rec.inst_count = 0;
    b_rec.insts[0] = .{ .op = .const_int, .dest = acc_v, .imm = 0 };
    b_rec.insts[1] = .{ .op = .jump, .target_block = b_loop_idx };
    b_rec.inst_count = 2;

    // Populate b_exit: return acc_v + param_v
    b_exit.inst_count = 0;
    b_exit.insts[0] = .{ .op = .add, .dest = exit_res_v, .src1 = acc_v, .src2 = param_v };
    b_exit.insts[1] = .{ .op = .ret, .src1 = exit_res_v };
    b_exit.inst_count = 2;

    return true;
}

// ════════════════════════════════════════════════════════════════════════════
// Dominator-Tree Global Value Numbering (-O2)
// ════════════════════════════════════════════════════════════════════════════

const GVNEntry = struct {
    op: IROp,
    a: u16,
    b: u16,
    imm: i64,
    vreg: u16,
};

fn globalValueNumbering(f: *IRFn) bool {
    if (f.block_count == 0) return false;

    var def_count: [MAX_TRACKED_VREGS]u16 = undefined;
    isSingleDefVregTable(f, &def_count);

    var cfg: CFGInfo = undefined;
    buildCFGInfo(f, &cfg);

    var const_known: [MAX_TRACKED_VREGS]bool = @splat(false);
    var const_val: [MAX_TRACKED_VREGS]i64 = @splat(0);
    var table: [512]GVNEntry = undefined;
    var table_len: usize = 0;
    var changed = false;

    gvnBlock(f, &cfg, 0, &def_count, &const_known, &const_val, &table, &table_len, &changed);
    return changed;
}

fn gvnBlock(
    f: *IRFn,
    cfg: *const CFGInfo,
    bi: u16,
    def_count: *const [MAX_TRACKED_VREGS]u16,
    const_known: *[MAX_TRACKED_VREGS]bool,
    const_val: *[MAX_TRACKED_VREGS]i64,
    table: *[512]GVNEntry,
    table_len: *usize,
    changed: *bool,
) void {
    const saved_len = table_len.*;
    var ck_undo: [256]u16 = undefined;
    var ck_undo_len: usize = 0;

    const b = &f.blocks[bi];
    for (0..b.inst_count) |ii| {
        const inst = &b.insts[ii];
        if (inst.dest == 0 or inst.dest >= MAX_TRACKED_VREGS or def_count[inst.dest] != 1) continue;

        switch (inst.op) {
            .const_int => {
                if (!const_known[inst.dest] and ck_undo_len < ck_undo.len) {
                    ck_undo[ck_undo_len] = inst.dest;
                    ck_undo_len += 1;
                }
                const_known[inst.dest] = true;
                const_val[inst.dest] = inst.imm;

                for (table[0..table_len.*]) |e| {
                    if (e.op == .const_int and e.imm == inst.imm) {
                        inst.* = .{ .op = .copy, .dest = inst.dest, .src1 = e.vreg };
                        changed.* = true;
                        break;
                    }
                } else if (table_len.* < table.len) {
                    table[table_len.*] = .{ .op = .const_int, .a = 0, .b = 0, .imm = inst.imm, .vreg = inst.dest };
                    table_len.* += 1;
                }
            },
            .copy => {
                if (inst.src1 > 0 and inst.src1 < MAX_TRACKED_VREGS and const_known[inst.src1]) {
                    const v = const_val[inst.src1];
                    inst.* = .{ .op = .const_int, .dest = inst.dest, .imm = v };
                    if (!const_known[inst.dest] and ck_undo_len < ck_undo.len) {
                        ck_undo[ck_undo_len] = inst.dest;
                        ck_undo_len += 1;
                    }
                    const_known[inst.dest] = true;
                    const_val[inst.dest] = v;
                    changed.* = true;
                }
            },
            .add,
            .sub,
            .mul,
            .shl,
            .shr,
            .ushr,
            .bit_and,
            .bit_or,
            .bit_xor,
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
            => {
                if (inst.src1 > 0 and inst.src1 < MAX_TRACKED_VREGS and
                    inst.src2 > 0 and inst.src2 < MAX_TRACKED_VREGS and
                    const_known[inst.src1] and const_known[inst.src2])
                {
                    if (foldBinaryConsts(inst.op, const_val[inst.src1], const_val[inst.src2])) |res| {
                        inst.* = .{ .op = .const_int, .dest = inst.dest, .imm = res };
                        if (!const_known[inst.dest] and ck_undo_len < ck_undo.len) {
                            ck_undo[ck_undo_len] = inst.dest;
                            ck_undo_len += 1;
                        }
                        const_known[inst.dest] = true;
                        const_val[inst.dest] = res;
                        changed.* = true;
                        continue;
                    }
                }
                if (inst.src1 > 0 and inst.src2 > 0 and def_count[inst.src1] == 1 and def_count[inst.src2] == 1) {
                    var ka = inst.src1;
                    var kb = inst.src2;
                    if (isCommutative(inst.op) and ka > kb) {
                        const tmp = ka;
                        ka = kb;
                        kb = tmp;
                    }
                    for (table[0..table_len.*]) |e| {
                        if (e.op == inst.op and e.a == ka and e.b == kb) {
                            inst.* = .{ .op = .copy, .dest = inst.dest, .src1 = e.vreg };
                            changed.* = true;
                            break;
                        }
                    } else if (table_len.* < table.len) {
                        table[table_len.*] = .{ .op = inst.op, .a = ka, .b = kb, .imm = 0, .vreg = inst.dest };
                        table_len.* += 1;
                    }
                }
            },
            .neg, .bit_not, .logic_not, .sext8, .sext16, .sext32, .zext8, .zext16, .zext32 => {
                if (inst.src1 > 0 and inst.src1 < MAX_TRACKED_VREGS and const_known[inst.src1]) {
                    const res = foldUnaryConst(inst.op, const_val[inst.src1]);
                    inst.* = .{ .op = .const_int, .dest = inst.dest, .imm = res };
                    if (!const_known[inst.dest] and ck_undo_len < ck_undo.len) {
                        ck_undo[ck_undo_len] = inst.dest;
                        ck_undo_len += 1;
                    }
                    const_known[inst.dest] = true;
                    const_val[inst.dest] = res;
                    changed.* = true;
                } else if (inst.src1 > 0 and def_count[inst.src1] == 1) {
                    for (table[0..table_len.*]) |e| {
                        if (e.op == inst.op and e.a == inst.src1) {
                            inst.* = .{ .op = .copy, .dest = inst.dest, .src1 = e.vreg };
                            changed.* = true;
                            break;
                        }
                    } else if (table_len.* < table.len) {
                        table[table_len.*] = .{ .op = inst.op, .a = inst.src1, .b = 0, .imm = 0, .vreg = inst.dest };
                        table_len.* += 1;
                    }
                }
            },
            else => {},
        }
    }

    // Fold cond_jump using dominated constant condition
    if (b.inst_count > 0) {
        const term = &b.insts[b.inst_count - 1];
        if (term.op == .cond_jump and term.src1 > 0 and term.src1 < MAX_TRACKED_VREGS and const_known[term.src1]) {
            const tgt = if (const_val[term.src1] != 0) term.target_block else term.alt_block;
            term.* = .{ .op = .jump, .target_block = tgt };
            changed.* = true;
        }
    }

    for (0..cfg.dom_child_cnt[bi]) |ci| {
        const child = cfg.dom_children[bi][ci];
        gvnBlock(f, cfg, child, def_count, const_known, const_val, table, table_len, changed);
    }

    table_len.* = saved_len;
    while (ck_undo_len > 0) {
        ck_undo_len -= 1;
        const_known[ck_undo[ck_undo_len]] = false;
    }
}

// ════════════════════════════════════════════════════════════════════════════
// Natural-Loop Invariant Code Motion (-O2)
// ════════════════════════════════════════════════════════════════════════════

fn loopInvariantCodeMotion(f: *IRFn) bool {
    if (f.block_count < 2 or f.block_count > 128) return false;
    var cfg: CFGInfo = undefined;
    buildCFGInfo(f, &cfg);

    // Map each single-def vreg to its defining block + record single-def constants for safe shift LICM
    var def_count: [MAX_TRACKED_VREGS]u16 = undefined;
    isSingleDefVregTable(f, &def_count);
    var def_blk: [MAX_TRACKED_VREGS]i16 = @splat(-1);
    var const_known: [MAX_TRACKED_VREGS]bool = @splat(false);
    var const_val: [MAX_TRACKED_VREGS]i64 = @splat(0);
    for (0..f.block_count) |bi| {
        for (0..f.blocks[bi].inst_count) |ii| {
            const inst = f.blocks[bi].insts[ii];
            const d = inst.dest;
            if (d > 0 and d < MAX_TRACKED_VREGS and def_count[d] == 1) {
                def_blk[d] = @intCast(bi);
                if (inst.op == .const_int) {
                    const_known[d] = true;
                    const_val[d] = inst.imm;
                }
            }
        }
    }

    var changed = false;

    // Find backedges u -> h where h dominates u
    for (0..f.block_count) |u_usize| {
        const u: u16 = @intCast(u_usize);
        var succs: [2]u16 = undefined;
        const sc = getSuccs(&f.blocks[u], &succs);
        for (0..sc) |si| {
            const h = succs[si];
            if (h >= f.block_count or !dominates(&cfg, h, u)) continue;

            // Collect natural loop blocks via reverse DFS from u stopping at h
            var in_loop: u128 = (@as(u128, 1) << @intCast(h)) | (@as(u128, 1) << @intCast(u));
            var work: [MAX_BLOCKS_PER_FN]u16 = undefined;
            var wlen: usize = 0;
            if (u != h) {
                work[0] = u;
                wlen = 1;
            }
            while (wlen > 0) {
                wlen -= 1;
                const cur = work[wlen];
                for (0..cfg.pred_cnt[cur]) |pi| {
                    const p = cfg.preds[cur][pi];
                    if ((in_loop & (@as(u128, 1) << @intCast(p))) == 0) {
                        in_loop |= (@as(u128, 1) << @intCast(p));
                        work[wlen] = p;
                        wlen += 1;
                    }
                }
            }

            // Locate a unique non-loop preheader predecessor ending in jump h
            var non_loop_preds: u16 = 0;
            var preheader: u16 = 0xFFFF;
            for (0..cfg.pred_cnt[h]) |pi| {
                const p = cfg.preds[h][pi];
                if ((in_loop & (@as(u128, 1) << @intCast(p))) == 0) {
                    non_loop_preds += 1;
                    preheader = p;
                }
            }
            if (non_loop_preds != 1 or preheader >= f.block_count) continue;
            const pb = &f.blocks[preheader];
            if (pb.inst_count == 0 or pb.insts[pb.inst_count - 1].op != .jump or pb.insts[pb.inst_count - 1].target_block != h) continue;

            // Hoist pure loop-invariant instructions into preheader (before its jump)
            var hoist_iter: u32 = 0;
            while (hoist_iter < 4) : (hoist_iter += 1) {
                var hoisted_any = false;
                for (0..f.block_count) |bi_usize| {
                    if ((in_loop & (@as(u128, 1) << @intCast(bi_usize))) == 0) continue;
                    // Only hoist from blocks that dominate all loop exits or header itself when pure/non-trapping
                    var lb = &f.blocks[bi_usize];
                    var wi: u16 = 0;
                    var ri: u16 = 0;
                    while (ri < lb.inst_count) : (ri += 1) {
                        const inst = lb.insts[ri];
                        const is_safe_shift = (inst.op == .shl or inst.op == .shr or inst.op == .ushr) and
                            inst.src2 > 0 and inst.src2 < MAX_TRACKED_VREGS and
                            const_known[inst.src2] and const_val[inst.src2] >= 0 and const_val[inst.src2] < 64;
                        const is_shift = (inst.op == .shl or inst.op == .shr or inst.op == .ushr);
                        const can_hoist = (!inst.op.hasSideEffects() and
                            !inst.op.isTerminator() and
                            inst.op != .phi and
                            inst.op != .nop and
                            inst.op != .load_local and
                            inst.op != .addr_of and
                            inst.op != .alloca and
                            (!is_shift or is_safe_shift) and
                            inst.dest > 0 and inst.dest < MAX_TRACKED_VREGS and
                            def_count[inst.dest] == 1 and
                            opDefinedOutside(inst.src1, in_loop, &def_blk, &def_count) and
                            opDefinedOutside(inst.src2, in_loop, &def_blk, &def_count) and
                            argsDefinedOutside(&inst, in_loop, &def_blk, &def_count) and
                            pb.inst_count < MAX_INSTS_PER_BLOCK - 1);

                        if (can_hoist and @as(u16, @intCast(bi_usize)) != preheader) {
                            // Insert before preheader's jump
                            const jmp_inst = pb.insts[pb.inst_count - 1];
                            pb.insts[pb.inst_count - 1] = inst;
                            pb.insts[pb.inst_count] = jmp_inst;
                            pb.inst_count += 1;
                            def_blk[inst.dest] = @intCast(preheader);
                            hoisted_any = true;
                            changed = true;
                            continue;
                        }
                        lb.insts[wi] = inst;
                        wi += 1;
                    }
                    lb.inst_count = wi;
                }
                if (!hoisted_any) break;
            }
        }
    }
    return changed;
}

fn opDefinedOutside(v: u16, in_loop: u128, def_blk: *const [MAX_TRACKED_VREGS]i16, def_count: *const [MAX_TRACKED_VREGS]u16) bool {
    if (v == 0) return true;
    if (v >= MAX_TRACKED_VREGS or def_count[v] != 1) return false;
    const db = def_blk[v];
    if (db < 0) return false;
    return (in_loop & (@as(u128, 1) << @intCast(db))) == 0;
}

fn argsDefinedOutside(inst: *const IRInst, in_loop: u128, def_blk: *const [MAX_TRACKED_VREGS]i16, def_count: *const [MAX_TRACKED_VREGS]u16) bool {
    for (0..@min(inst.arg_count, inst.args.len)) |ai| {
        if (!opDefinedOutside(inst.args[ai], in_loop, def_blk, def_count)) return false;
    }
    return true;
}

// ════════════════════════════════════════════════════════════════════════════
// Critical-Edge-Safe SSA Destruction (-O2)
// ════════════════════════════════════════════════════════════════════════════

fn destructSSA(f: *IRFn) void {
    // 1. Split any critical edge P -> B where P ends in cond_jump and B begins with .phi
    var has_phi_blk: [MAX_BLOCKS_PER_FN]bool = @splat(false);
    for (0..f.block_count) |bi| {
        if (f.blocks[bi].inst_count > 0 and f.blocks[bi].insts[0].op == .phi) {
            has_phi_blk[bi] = true;
        }
    }

    var pi: u16 = 0;
    const orig_block_count = f.block_count;
    while (pi < orig_block_count) : (pi += 1) {
        var pb = &f.blocks[pi];
        if (pb.inst_count == 0) continue;
        var term = &pb.insts[pb.inst_count - 1];
        if (term.op != .cond_jump) continue;
        if (term.target_block == term.alt_block) {
            term.* = .{ .op = .jump, .target_block = term.target_block };
            continue;
        }

        if (term.target_block < orig_block_count and has_phi_blk[term.target_block] and f.block_count < MAX_BLOCKS_PER_FN) {
            const tgt = term.target_block;
            const edge_blk = f.block_count;
            f.block_count += 1;
            f.blocks[edge_blk] = .{ .label = edge_blk, .inst_count = 1 };
            f.blocks[edge_blk].insts[0] = .{ .op = .jump, .target_block = tgt };
            term.target_block = edge_blk;
            remapPhiPred(&f.blocks[tgt], pi, edge_blk);
        }
        if (term.alt_block < orig_block_count and has_phi_blk[term.alt_block] and f.block_count < MAX_BLOCKS_PER_FN) {
            const alt = term.alt_block;
            const edge_blk = f.block_count;
            f.block_count += 1;
            f.blocks[edge_blk] = .{ .label = edge_blk, .inst_count = 1 };
            f.blocks[edge_blk].insts[0] = .{ .op = .jump, .target_block = alt };
            term.alt_block = edge_blk;
            remapPhiPred(&f.blocks[alt], pi, edge_blk);
        }
    }

    // 2. For every block B with phis, emit sequentialized parallel copies in each predecessor P
    const CopyPair = struct { dst: u16, src: u16, active: bool };
    for (0..f.block_count) |bi| {
        const b = &f.blocks[bi];
        if (b.inst_count == 0 or b.insts[0].op != .phi) continue;

        // Gather unique predecessors referenced by phis in B
        var preds: [32]u16 = undefined;
        var pcnt: usize = 0;
        for (0..b.inst_count) |ii| {
            const inst = b.insts[ii];
            if (inst.op != .phi) break;
            for (0..inst.arg_count) |ak| {
                const pb_idx = inst.phi_blocks[ak];
                var found = false;
                for (preds[0..pcnt]) |ex| {
                    if (ex == pb_idx) {
                        found = true;
                        break;
                    }
                }
                if (!found and pcnt < preds.len) {
                    preds[pcnt] = pb_idx;
                    pcnt += 1;
                }
            }
        }

        for (preds[0..pcnt]) |pred_bi| {
            if (pred_bi >= f.block_count) continue;
            var pairs: [32]CopyPair = undefined;
            var pair_cnt: usize = 0;
            for (0..b.inst_count) |ii| {
                const inst = b.insts[ii];
                if (inst.op != .phi) break;
                for (0..inst.arg_count) |ak| {
                    if (inst.phi_blocks[ak] == pred_bi) {
                        if (inst.dest != 0 and inst.dest != inst.args[ak] and pair_cnt < pairs.len) {
                            pairs[pair_cnt] = .{ .dst = inst.dest, .src = inst.args[ak], .active = true };
                            pair_cnt += 1;
                        }
                        break;
                    }
                }
            }

            if (pair_cnt == 0) continue;
            var pred_blk = &f.blocks[pred_bi];
            if (pred_blk.inst_count == 0) continue;
            const jmp_inst = pred_blk.insts[pred_blk.inst_count - 1];
            var emit_pos: u16 = pred_blk.inst_count - 1;

            // Emit zero-inits for undef (src == 0)
            for (0..pair_cnt) |k| {
                if (pairs[k].src == 0 and emit_pos < MAX_INSTS_PER_BLOCK - 1) {
                    pred_blk.insts[emit_pos] = .{ .op = .const_int, .dest = pairs[k].dst, .imm = 0 };
                    emit_pos += 1;
                    pairs[k].active = false;
                }
            }

            // Sequentialize remaining parallel copies, breaking cycles with fresh temp vreg
            var remaining = true;
            while (remaining) {
                remaining = false;
                var progressed = false;
                for (0..pair_cnt) |k| {
                    if (!pairs[k].active) continue;
                    remaining = true;
                    // Check if pairs[k].dst is read as src by any other active pair
                    var read_by_other = false;
                    for (0..pair_cnt) |m| {
                        if (m != k and pairs[m].active and pairs[m].src == pairs[k].dst) {
                            read_by_other = true;
                            break;
                        }
                    }
                    if (!read_by_other) {
                        if (emit_pos < MAX_INSTS_PER_BLOCK - 1) {
                            pred_blk.insts[emit_pos] = .{ .op = .copy, .dest = pairs[k].dst, .src1 = pairs[k].src };
                            emit_pos += 1;
                        }
                        pairs[k].active = false;
                        progressed = true;
                        break;
                    }
                }
                if (remaining and !progressed) {
                    // Break cycle by copying first active pair's dst to a fresh temp
                    for (0..pair_cnt) |k| {
                        if (!pairs[k].active) continue;
                        const victim = pairs[k].dst;
                        if (f.vreg_count < MAX_TRACKED_VREGS and emit_pos < MAX_INSTS_PER_BLOCK - 1) {
                            const tmp = f.vreg_count;
                            f.vreg_count += 1;
                            pred_blk.insts[emit_pos] = .{ .op = .copy, .dest = tmp, .src1 = victim };
                            emit_pos += 1;
                            for (0..pair_cnt) |m| {
                                if (pairs[m].active and pairs[m].src == victim) pairs[m].src = tmp;
                            }
                        } else {
                            pairs[k].active = false;
                        }
                        break;
                    }
                }
            }

            pred_blk.insts[emit_pos] = jmp_inst;
            pred_blk.inst_count = emit_pos + 1;
        }
    }

    // 3. Remove all .phi instructions
    for (0..f.block_count) |bi| {
        var b = &f.blocks[bi];
        var wi: u16 = 0;
        for (0..b.inst_count) |ii| {
            if (b.insts[ii].op != .phi) {
                b.insts[wi] = b.insts[ii];
                wi += 1;
            }
        }
        b.inst_count = wi;
    }
}

fn remapPhiPred(b: *IRBlock, old_pred: u16, new_pred: u16) void {
    for (0..b.inst_count) |ii| {
        var inst = &b.insts[ii];
        if (inst.op != .phi) break;
        for (0..inst.arg_count) |ak| {
            if (inst.phi_blocks[ak] == old_pred) inst.phi_blocks[ak] = new_pred;
        }
    }
}

// ════════════════════════════════════════════════════════════════════════════
// Standard Intra/Global Optimization Passes (-O1 and -O2)
// ════════════════════════════════════════════════════════════════════════════

fn isSingleDefVregTable(f: *const IRFn, def_count: *[MAX_TRACKED_VREGS]u16) void {
    @memset(def_count, 0);
    var bi: u16 = 0;
    while (bi < f.block_count) : (bi += 1) {
        const b = &f.blocks[bi];
        var ii: u16 = 0;
        while (ii < b.inst_count) : (ii += 1) {
            const d = b.insts[ii].dest;
            if (d > 0 and d < MAX_TRACKED_VREGS) {
                def_count[d] = def_count[d] +| 1;
            }
        }
    }
}

fn rewriteInstUses(inst: *IRInst, repl: []const u16) bool {
    var changed = false;
    if (inst.src1 > 0 and inst.src1 < repl.len and repl[inst.src1] != 0 and repl[inst.src1] != inst.src1) {
        inst.src1 = repl[inst.src1];
        changed = true;
    }
    if (inst.src2 > 0 and inst.src2 < repl.len and repl[inst.src2] != 0 and repl[inst.src2] != inst.src2) {
        inst.src2 = repl[inst.src2];
        changed = true;
    }
    var ai: usize = 0;
    while (ai < inst.arg_count and ai < inst.args.len) : (ai += 1) {
        const a = inst.args[ai];
        if (a > 0 and a < repl.len and repl[a] != 0 and repl[a] != a) {
            inst.args[ai] = repl[a];
            changed = true;
        }
    }
    return changed;
}

/// Bounded-table copy propagation for single-block functions. Equivalent to
/// `globalCopyPropagate` when a function has one block and at most 24
/// instructions: every vreg is still required to have exactly one definition
/// module-wide (a one-block function), so `copy_of` cannot need more than 24
/// entries and resolving chains within them is complete.
var in_small_fallback: bool = false;

fn globalCopyPropagateSmall(f: *IRFn) bool {
    if (f.block_count != 1) return false;
    const b = &f.blocks[0];
    if (b.inst_count == 0) return false;

    var dests: [24]u16 = undefined;
    var n: usize = 0;
    for (0..b.inst_count) |ii| {
        const d = b.insts[ii].dest;
        if (d > 0 and d < MAX_TRACKED_VREGS) {
            for (dests[0..n]) |seen| {
                if (seen == d) {
                    n = 25;
                    break;
                } // duplicate def: bail out
            }
            if (n >= 24) {
                in_small_fallback = true;
                defer in_small_fallback = false;
                return globalCopyPropagate(f);
            }
            dests[n] = d;
            n += 1;
        }
    }
    // Every vreg defined here is defined exactly once (one block, unique dests),
    // which is what the general pass spends a full 4096-entry def-count scan on.
    var src: [24]u16 = @splat(0);
    for (0..b.inst_count) |ii| {
        const inst = b.insts[ii];
        if (inst.op != .copy or inst.dest == 0 or inst.src1 == 0 or inst.dest == inst.src1) continue;
        for (dests[0..n], 0..) |d, k| {
            if (d == inst.dest) {
                src[k] = inst.src1;
                break;
            }
        }
    }

    var changed = false;
    for (0..b.inst_count) |ii| {
        const inst = &f.blocks[0].insts[ii];
        if (inst.src1 > 0) {
            var cur = inst.src1;
            var steps: u32 = 0;
            while (steps < 16) : (steps += 1) {
                var next: u16 = 0;
                for (dests[0..n], 0..) |d, k| {
                    if (d == cur and src[k] != 0 and src[k] != cur) {
                        next = src[k];
                        break;
                    }
                }
                if (next == 0) break;
                cur = next;
            }
            if (cur != inst.src1) {
                inst.src1 = cur;
                changed = true;
            }
        }
        if (inst.src2 > 0) {
            var cur = inst.src2;
            var steps: u32 = 0;
            while (steps < 16) : (steps += 1) {
                var next: u16 = 0;
                for (dests[0..n], 0..) |d, k| {
                    if (d == cur and src[k] != 0 and src[k] != cur) {
                        next = src[k];
                        break;
                    }
                }
                if (next == 0) break;
                cur = next;
            }
            if (cur != inst.src2) {
                inst.src2 = cur;
                changed = true;
            }
        }
        var ai: usize = 0;
        while (ai < inst.arg_count and ai < inst.args.len) : (ai += 1) {
            if (inst.args[ai] > 0) {
                var cur = inst.args[ai];
                var steps: u32 = 0;
                while (steps < 16) : (steps += 1) {
                    var next: u16 = 0;
                    for (dests[0..n], 0..) |d, k| {
                        if (d == cur and src[k] != 0 and src[k] != cur) {
                            next = src[k];
                            break;
                        }
                    }
                    if (next == 0) break;
                    cur = next;
                }
                if (cur != inst.args[ai]) {
                    inst.args[ai] = cur;
                    changed = true;
                }
            }
        }
    }
    return changed;
}

fn globalCopyPropagate(f: *IRFn) bool {
    // Fast path for the overwhelmingly common tiny function (a helper that is a
    // few instructions in a single block, where there is at most one candidate
    // copy per instruction). At -O2 this pass runs four times per function, so on
    // a module of many small functions the fixed cost of clearing and scanning the
    // 4096-entry tables dominated the actual work.
    if (!in_small_fallback and f.block_count == 1 and f.blocks[0].inst_count <= 24) {
        return globalCopyPropagateSmall(f);
    }

    var def_count: [MAX_TRACKED_VREGS]u16 = undefined;
    isSingleDefVregTable(f, &def_count);

    var copy_of: [MAX_TRACKED_VREGS]u16 = @splat(0);
    var bi: u16 = 0;
    while (bi < f.block_count) : (bi += 1) {
        const b = &f.blocks[bi];
        var ii: u16 = 0;
        while (ii < b.inst_count) : (ii += 1) {
            const inst = b.insts[ii];
            if (inst.op == .copy and inst.dest > 0 and inst.dest < MAX_TRACKED_VREGS and
                inst.src1 > 0 and inst.src1 < MAX_TRACKED_VREGS and
                def_count[inst.dest] == 1 and def_count[inst.src1] == 1 and
                inst.dest != inst.src1)
            {
                copy_of[inst.dest] = inst.src1;
            }
        }
    }

    var v: usize = 1;
    while (v < MAX_TRACKED_VREGS) : (v += 1) {
        var cur = copy_of[v];
        if (cur == 0) continue;
        var steps: u32 = 0;
        while (cur > 0 and cur < MAX_TRACKED_VREGS and copy_of[cur] != 0 and steps < 16) : (steps += 1) {
            cur = copy_of[cur];
        }
        copy_of[v] = if (cur != v) cur else 0;
    }

    var changed = false;
    bi = 0;
    while (bi < f.block_count) : (bi += 1) {
        const b = &f.blocks[bi];
        var ii: u16 = 0;
        while (ii < b.inst_count) : (ii += 1) {
            // A phi operand is not a plain use of the value: it names the value
            // that is live on one *specific* incoming edge. Rewriting it to the
            // copy's source drops the "defined on this edge" guarantee and makes
            // the merge read whatever the source happens to hold - the -O2 bug
            // where a phi {16, 18} collapsed to {16, 9} and read a stale v9.
            if (b.insts[ii].op == .phi) {
                var bad = false;
                for (b.insts[ii].args[0..b.insts[ii].arg_count]) |arg| {
                    if (arg > 0 and arg < MAX_TRACKED_VREGS and copy_of[arg] != 0) bad = true;
                }
                if (bad) continue;
            }
            if (rewriteInstUses(&b.insts[ii], &copy_of)) changed = true;
        }
    }
    return changed;
}

const ExprKey = struct {
    op: IROp,
    a: u16,
    b: u16,
    imm: i64,
    vreg: u16,
};

fn isCommutative(op: IROp) bool {
    return switch (op) {
        .add, .mul, .bit_and, .bit_or, .bit_xor, .cmp_eq, .cmp_ne => true,
        else => false,
    };
}

fn foldUnaryConst(op: IROp, a: i64) i64 {
    const ua: u64 = @bitCast(a);
    return switch (op) {
        .neg => -%a,
        .bit_not => ~a,
        .logic_not => if (a == 0) 1 else 0,
        .sext8 => @as(i8, @truncate(a)),
        .sext16 => @as(i16, @truncate(a)),
        .sext32 => @as(i32, @truncate(a)),
        .zext8 => @intCast(@as(u8, @truncate(ua))),
        .zext16 => @intCast(@as(u16, @truncate(ua))),
        .zext32 => @intCast(@as(u32, @truncate(ua))),
        else => a,
    };
}

fn foldBinaryConsts(op: IROp, a: i64, bv: i64) ?i64 {
    const ua: u64 = @bitCast(a);
    const ub: u64 = @bitCast(bv);
    return switch (op) {
        .add => a +% bv,
        .sub => a -% bv,
        .mul => a *% bv,
        .div => if (bv != 0 and !(a == std.math.minInt(i64) and bv == -1)) @divTrunc(a, bv) else null,
        .udiv => if (ub != 0) @bitCast(ua / ub) else null,
        .mod => if (bv != 0 and !(a == std.math.minInt(i64) and bv == -1)) @rem(a, bv) else null,
        .umod => if (ub != 0) @bitCast(ua % ub) else null,
        .shl => if (bv >= 0 and bv < 64) @as(i64, @bitCast(ua << @as(u6, @intCast(bv)))) else null,
        .shr => if (bv >= 0 and bv < 64) a >> @as(u6, @intCast(bv)) else null,
        .ushr => if (bv >= 0 and bv < 64) @bitCast(ua >> @as(u6, @intCast(bv))) else null,
        .bit_and => a & bv,
        .bit_or => a | bv,
        .bit_xor => a ^ bv,
        .cmp_eq => if (a == bv) @as(i64, 1) else 0,
        .cmp_ne => if (a != bv) @as(i64, 1) else 0,
        .cmp_lt => if (a < bv) @as(i64, 1) else 0,
        .cmp_le => if (a <= bv) @as(i64, 1) else 0,
        .cmp_gt => if (a > bv) @as(i64, 1) else 0,
        .cmp_ge => if (a >= bv) @as(i64, 1) else 0,
        .ucmp_lt => if (ua < ub) @as(i64, 1) else 0,
        .ucmp_le => if (ua <= ub) @as(i64, 1) else 0,
        .ucmp_gt => if (ua > ub) @as(i64, 1) else 0,
        .ucmp_ge => if (ua >= ub) @as(i64, 1) else 0,
        else => null,
    };
}

// Sparse conditional constant propagation across SSA values and executable CFG edges.
// The three-point lattice is monotone: unknown -> constant -> overdefined.
// Only non-trapping integer folds are materialized; a division/remainder/shift
// whose constant operands would trap stays as an overdefined runtime operation.
const SccpKind = enum(u8) { unknown, constant, overdefined };
const SccpValue = struct {
    kind: SccpKind = .unknown,
    constant: i64 = 0,
};
const SCCP_EDGE_WORDS = (MAX_BLOCKS_PER_FN + 63) / 64;

fn sccpRead(values: *const [MAX_TRACKED_VREGS]SccpValue, v: u16) SccpValue {
    if (v == 0 or v >= MAX_TRACKED_VREGS) return .{ .kind = .overdefined };
    return values[v];
}

fn sccpJoin(a: SccpValue, b: SccpValue) SccpValue {
    if (a.kind == .unknown) return b;
    if (b.kind == .unknown) return a;
    if (a.kind == .overdefined or b.kind == .overdefined) return .{ .kind = .overdefined };
    if (a.constant == b.constant) return a;
    return .{ .kind = .overdefined };
}

fn sccpSame(a: SccpValue, b: SccpValue) bool {
    return a.kind == b.kind and (a.kind != .constant or a.constant == b.constant);
}

fn sccpUpdate(values: *[MAX_TRACKED_VREGS]SccpValue, v: u16, candidate: SccpValue) bool {
    if (v == 0 or v >= MAX_TRACKED_VREGS) return false;
    const next = sccpJoin(values[v], candidate);
    if (sccpSame(values[v], next)) return false;
    values[v] = next;
    return true;
}

fn sccpEdgeIsExecutable(edges: *const [MAX_BLOCKS_PER_FN][SCCP_EDGE_WORDS]u64, from: u16, to: u16) bool {
    const word: usize = @as(usize, from) / 64;
    const bit: u6 = @intCast(@as(usize, from) % 64);
    return (edges[to][word] & (@as(u64, 1) << bit)) != 0;
}

fn sccpMarkEdge(
    f: *const IRFn,
    edges: *[MAX_BLOCKS_PER_FN][SCCP_EDGE_WORDS]u64,
    executable: *[MAX_BLOCKS_PER_FN]bool,
    from: u16,
    to: u16,
) bool {
    if (from >= f.block_count or to >= f.block_count) return false;
    const word: usize = @as(usize, from) / 64;
    const bit: u6 = @intCast(@as(usize, from) % 64);
    const mask = @as(u64, 1) << bit;
    var changed = false;
    if ((edges[to][word] & mask) == 0) {
        edges[to][word] |= mask;
        changed = true;
    }
    if (!executable[to]) {
        executable[to] = true;
        changed = true;
    }
    return changed;
}

fn sccpBinaryOp(op: IROp) bool {
    return switch (op) {
        .add, .sub, .mul, .div, .udiv, .mod, .umod, .shl, .shr, .ushr, .bit_and, .bit_or, .bit_xor, .cmp_eq, .cmp_ne, .cmp_lt, .cmp_le, .cmp_gt, .cmp_ge, .ucmp_lt, .ucmp_le, .ucmp_gt, .ucmp_ge => true,
        else => false,
    };
}

fn sccpTransfer(
    inst: *const IRInst,
    block: u16,
    values: *const [MAX_TRACKED_VREGS]SccpValue,
    edges: *const [MAX_BLOCKS_PER_FN][SCCP_EDGE_WORDS]u64,
) SccpValue {
    switch (inst.op) {
        .const_int => return .{ .kind = .constant, .constant = inst.imm },
        .copy => return sccpRead(values, inst.src1),
        .phi => {
            var result = SccpValue{};
            const count = @min(@as(usize, inst.arg_count), inst.args.len);
            for (0..count) |i| {
                const pred = inst.phi_blocks[i];
                if (pred >= MAX_BLOCKS_PER_FN or !sccpEdgeIsExecutable(edges, pred, block)) continue;
                result = sccpJoin(result, sccpRead(values, inst.args[i]));
            }
            return result;
        },
        .select => {
            const cond = sccpRead(values, inst.src1);
            const true_v = sccpRead(values, inst.src2);
            const false_v = sccpRead(values, if (inst.arg_count > 0) inst.args[0] else 0);
            if (cond.kind == .constant) return if (cond.constant != 0) true_v else false_v;
            return sccpJoin(true_v, false_v);
        },
        .neg, .bit_not, .logic_not, .sext8, .sext16, .sext32, .zext8, .zext16, .zext32 => {
            const src = sccpRead(values, inst.src1);
            return switch (src.kind) {
                .unknown => .{},
                .overdefined => .{ .kind = .overdefined },
                .constant => .{ .kind = .constant, .constant = foldUnaryConst(inst.op, src.constant) },
            };
        },
        else => {},
    }
    if (sccpBinaryOp(inst.op)) {
        const lhs = sccpRead(values, inst.src1);
        const rhs = sccpRead(values, inst.src2);
        if (lhs.kind == .overdefined or rhs.kind == .overdefined) return .{ .kind = .overdefined };
        if (lhs.kind == .constant and rhs.kind == .constant) {
            if (foldBinaryConsts(inst.op, lhs.constant, rhs.constant)) |result| {
                return .{ .kind = .constant, .constant = result };
            }
            // A zero divisor, signed MIN/-1, or invalid shift count may trap.
            // Keep the original instruction so its observable trap is retained.
            return .{ .kind = .overdefined };
        }
        return .{};
    }
    // Calls, loads, pointer/memory operations, floating-point operations, and
    // other runtime producers are deliberately not interpreted by SCCP.
    return .{ .kind = .overdefined };
}

/// Fold values and branches only on paths the current analysis proves reachable.
/// This pass requires unique SSA definitions; non-SSA functions are left intact.
fn sparseConditionalConstantPropagation(f: *IRFn) bool {
    if (f.block_count == 0 or f.block_count > MAX_BLOCKS_PER_FN or f.vreg_count == 0 or f.vreg_count >= MAX_TRACKED_VREGS) return false;

    var has_control = false;
    for (f.blocks[0..f.block_count]) |*block| {
        for (block.insts[0..block.inst_count]) |inst| {
            if (inst.op == .phi or inst.op == .select or inst.op == .cond_jump) {
                has_control = true;
                break;
            }
        }
        if (has_control) break;
    }
    if (!has_control) return false;

    var def_count: [MAX_TRACKED_VREGS]u16 = undefined;
    isSingleDefVregTable(f, &def_count);
    for (def_count[1..f.vreg_count]) |count| {
        if (count > 1) return false;
    }

    var values: [MAX_TRACKED_VREGS]SccpValue = undefined;
    @memset(&values, .{});
    var executable: [MAX_BLOCKS_PER_FN]bool = @splat(false);
    var edges: [MAX_BLOCKS_PER_FN][SCCP_EDGE_WORDS]u64 = undefined;
    for (&edges) |*row| @memset(row, 0);
    executable[0] = true;

    // Every lattice value can rise at most twice and every CFG edge becomes
    // executable once. The generous bounded iteration cap is proportional to
    // the function's block limit; on exhaustion we decline to rewrite anything.
    const round_limit: usize = @as(usize, f.block_count) * 4 + 8;
    var stable = false;
    var round: usize = 0;
    while (round < round_limit) : (round += 1) {
        var changed = false;
        for (0..f.block_count) |bi| {
            if (!executable[bi]) continue;
            const block = &f.blocks[bi];
            for (block.insts[0..block.inst_count]) |*inst| {
                if (inst.dest == 0 or inst.dest >= MAX_TRACKED_VREGS) continue;
                const candidate = sccpTransfer(inst, @intCast(bi), &values, &edges);
                if (sccpUpdate(&values, inst.dest, candidate)) changed = true;
            }
            if (block.inst_count == 0) continue;
            const term = block.insts[block.inst_count - 1];
            if (term.op == .jump) {
                if (sccpMarkEdge(f, &edges, &executable, @intCast(bi), term.target_block)) changed = true;
            } else if (term.op == .cond_jump) {
                const cond = sccpRead(&values, term.src1);
                if (cond.kind == .constant) {
                    const target = if (cond.constant != 0) term.target_block else term.alt_block;
                    if (sccpMarkEdge(f, &edges, &executable, @intCast(bi), target)) changed = true;
                } else if (cond.kind == .overdefined) {
                    if (sccpMarkEdge(f, &edges, &executable, @intCast(bi), term.target_block)) changed = true;
                    if (sccpMarkEdge(f, &edges, &executable, @intCast(bi), term.alt_block)) changed = true;
                }
            }
        }

        if (!changed) {
            // Valid IR normally has no unresolved values in reachable blocks.
            // Treat any remaining unknown producer/condition conservatively as
            // runtime-varying, then solve once more before deciding reachability.
            for (0..f.block_count) |bi| {
                if (!executable[bi]) continue;
                const block = &f.blocks[bi];
                for (block.insts[0..block.inst_count]) |inst| {
                    if (inst.dest > 0 and inst.dest < MAX_TRACKED_VREGS and values[inst.dest].kind == .unknown) {
                        if (sccpUpdate(&values, inst.dest, .{ .kind = .overdefined })) changed = true;
                    }
                }
                if (block.inst_count > 0) {
                    const term = block.insts[block.inst_count - 1];
                    if (term.op == .cond_jump and sccpRead(&values, term.src1).kind == .unknown) {
                        if (sccpUpdate(&values, term.src1, .{ .kind = .overdefined })) changed = true;
                    }
                }
            }
            if (changed) continue;
            stable = true;
            break;
        }
    }
    if (!stable) return false;

    var changed = false;
    for (0..f.block_count) |bi| {
        if (!executable[bi]) continue;
        const block = &f.blocks[bi];
        for (block.insts[0..block.inst_count]) |*inst| {
            if (inst.dest == 0 or inst.dest >= MAX_TRACKED_VREGS) continue;
            const value = values[inst.dest];
            if (value.kind != .constant) continue;
            if (inst.op == .const_int and inst.imm == value.constant) continue;
            inst.* = .{ .op = .const_int, .dest = inst.dest, .imm = value.constant };
            changed = true;
        }
        if (block.inst_count == 0) continue;
        const term = &block.insts[block.inst_count - 1];
        if (term.op != .cond_jump) continue;
        const cond = sccpRead(&values, term.src1);
        if (cond.kind != .constant) continue;
        const target = if (cond.constant != 0) term.target_block else term.alt_block;
        term.* = .{ .op = .jump, .target_block = target };
        changed = true;
    }
    return changed;
}

fn ensureBlockConst(
    f: *IRFn,
    b: *IRBlock,
    expr_table: *[128]ExprKey,
    expr_count: *usize,
    const_known: *[MAX_TRACKED_VREGS]bool,
    const_val: *[MAX_TRACKED_VREGS]i64,
    ii: *u16,
    val: i64,
) ?u16 {
    for (expr_table[0..expr_count.*]) |ek| {
        if (ek.op == .const_int and ek.imm == val) return ek.vreg;
    }
    if (b.inst_count + 1 > MAX_INSTS_PER_BLOCK or f.vreg_count + 1 >= MAX_TRACKED_VREGS) return null;
    const v = f.vreg_count;
    f.vreg_count += 1;
    var k: u16 = b.inst_count;
    while (k > ii.*) : (k -= 1) {
        b.insts[k] = b.insts[k - 1];
    }
    b.insts[ii.*] = .{ .op = .const_int, .dest = v, .imm = val };
    b.inst_count += 1;
    ii.* += 1;
    const_known[v] = true;
    const_val[v] = val;
    if (expr_count.* < expr_table.len) {
        expr_table[expr_count.*] = .{ .op = .const_int, .a = 0, .b = 0, .imm = val, .vreg = v };
        expr_count.* += 1;
    }
    return v;
}

fn localConstantFoldAndLVN(f: *IRFn) bool {
    var changed = false;

    var const_known: [MAX_TRACKED_VREGS]bool = @splat(false);
    var const_val: [MAX_TRACKED_VREGS]i64 = undefined;
    // `def_inst` is stamped with the owning block instead of being cleared to
    // null: only the current block's definitions are observable (the consumers
    // already re-check `b.insts[dii].dest == inst.src1`), and a stale index that
    // points into a *previous* block would be read out of the wrong array. A
    // generation stamp keeps the "cleared every block" semantics while touching
    // only the entries this block defined.
    var def_inst: [MAX_TRACKED_VREGS]u16 = undefined;
    var def_gen: [MAX_TRACKED_VREGS]u16 = @splat(0xFFFF);
    var expr_table: [128]ExprKey = undefined;
    // Vregs whose `const_known` entry is currently true, so the next block can
    // clear them without scanning the whole table.
    var dirty: [MAX_INSTS_PER_BLOCK * 2]u16 = undefined;
    var dirty_n: usize = 0;

    var bi: u16 = 0;
    while (bi < f.block_count) : (bi += 1) {
        var b = &f.blocks[bi];
        const cur_gen: u16 = bi;
        // Equivalent to zeroing both 4096-entry tables at every block boundary,
        // at a cost proportional to what the previous block actually wrote:
        // `dirty` holds exactly the vregs whose `const_known` is true, and
        // `def_gen` marks which block owns each `def_inst` entry. Zeroing the
        // full tables cost roughly 600 us per module at -O2 (1500 blocks x 8 KiB).
        for (dirty[0..dirty_n]) |d| const_known[d] = false;
        dirty_n = 0;
        var expr_count: usize = 0;

        var ii: u16 = 0;
        while (ii < b.inst_count) : (ii += 1) {
            var inst = &b.insts[ii];

            if (inst.dest > 0 and inst.dest < MAX_TRACKED_VREGS) {
                const_known[inst.dest] = false;
                def_gen[inst.dest] = cur_gen;
                var ei: usize = 0;
                while (ei < expr_count) {
                    if (expr_table[ei].a == inst.dest or expr_table[ei].b == inst.dest or expr_table[ei].vreg == inst.dest) {
                        expr_table[ei] = expr_table[expr_count - 1];
                        expr_count -= 1;
                    } else {
                        ei += 1;
                    }
                }
            }

            switch (inst.op) {
                .const_int => {
                    if (inst.dest > 0 and inst.dest < MAX_TRACKED_VREGS) {
                        const_known[inst.dest] = true;
                        if (dirty_n < dirty.len) {
                            dirty[dirty_n] = inst.dest;
                            dirty_n += 1;
                        }
                        const_val[inst.dest] = inst.imm;
                    }
                    for (expr_table[0..expr_count]) |ek| {
                        if (ek.op == .const_int and ek.imm == inst.imm) {
                            inst.* = .{ .op = .copy, .dest = inst.dest, .src1 = ek.vreg };
                            changed = true;
                            break;
                        }
                    } else if (inst.dest > 0 and expr_count < expr_table.len) {
                        expr_table[expr_count] = .{ .op = .const_int, .a = 0, .b = 0, .imm = inst.imm, .vreg = inst.dest };
                        expr_count += 1;
                    }
                },
                // select with both arms equal is just that value: `select c ? x : x`
                // -> x. ifConversion turns every if/else on a *single* variable
                // into one select per assigned local, so a diamond that assigns
                // one variable in each arm (the common recurrence case, e.g.
                // `a = b` in both arms of the Fibonacci loop) produces a select
                // whose arms are identical. Leaving it in place also keeps the
                // compare alive, and a compare with two users is exactly what
                // stops codegen from fusing it into `cmov`/`jcc` -- one dead
                // select made the whole inner loop run un-fused.
                .select => {
                    const true_v = inst.src2;
                    const false_v = if (inst.arg_count > 0) inst.args[0] else 0;
                    if (true_v == false_v) {
                        inst.* = .{ .op = .copy, .dest = inst.dest, .src1 = true_v };
                        changed = true;
                        continue;
                    }
                    // A known condition folds to the taken arm.
                    if (inst.src1 > 0 and inst.src1 < MAX_TRACKED_VREGS and const_known[inst.src1]) {
                        inst.* = .{ .op = .copy, .dest = inst.dest, .src1 = if (const_val[inst.src1] != 0) true_v else false_v };
                        changed = true;
                        continue;
                    }
                },
                .copy => {
                    if (inst.src1 > 0 and inst.src1 < MAX_TRACKED_VREGS and const_known[inst.src1]) {
                        const val = const_val[inst.src1];
                        inst.* = .{ .op = .const_int, .dest = inst.dest, .imm = val };
                        if (inst.dest > 0 and inst.dest < MAX_TRACKED_VREGS) {
                            const_known[inst.dest] = true;
                            if (dirty_n < dirty.len) {
                                dirty[dirty_n] = inst.dest;
                                dirty_n += 1;
                            }
                            const_val[inst.dest] = val;
                        }
                        changed = true;
                    }
                },
                .neg, .bit_not, .logic_not, .sext8, .sext16, .sext32, .zext8, .zext16, .zext32 => {
                    const s1_known = inst.src1 > 0 and inst.src1 < MAX_TRACKED_VREGS and const_known[inst.src1];
                    if (s1_known) {
                        const res = foldUnaryConst(inst.op, const_val[inst.src1]);
                        inst.* = .{ .op = .const_int, .dest = inst.dest, .imm = res };
                        if (inst.dest > 0 and inst.dest < MAX_TRACKED_VREGS) {
                            const_known[inst.dest] = true;
                            if (dirty_n < dirty.len) {
                                dirty[dirty_n] = inst.dest;
                                dirty_n += 1;
                            }
                            const_val[inst.dest] = res;
                        }
                        changed = true;
                    } else if (inst.src1 > 0 and inst.src1 < MAX_TRACKED_VREGS and def_gen[inst.src1] == cur_gen and (inst.op == .neg or inst.op == .bit_not)) {
                        const dii = def_inst[inst.src1];
                        if (b.insts[dii].dest == inst.src1 and b.insts[dii].op == inst.op) {
                            inst.* = .{ .op = .copy, .dest = inst.dest, .src1 = b.insts[dii].src1 };
                            changed = true;
                        }
                    } else if (inst.dest > 0) {
                        for (expr_table[0..expr_count]) |ek| {
                            if (ek.op == inst.op and ek.a == inst.src1) {
                                inst.* = .{ .op = .copy, .dest = inst.dest, .src1 = ek.vreg };
                                changed = true;
                                break;
                            }
                        } else if (expr_count < expr_table.len) {
                            expr_table[expr_count] = .{ .op = inst.op, .a = inst.src1, .b = 0, .imm = 0, .vreg = inst.dest };
                            expr_count += 1;
                        }
                    }
                },
                .add,
                .sub,
                .mul,
                .div,
                .udiv,
                .mod,
                .umod,
                .shl,
                .shr,
                .ushr,
                .bit_and,
                .bit_or,
                .bit_xor,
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
                => {
                    var s1_k = inst.src1 > 0 and inst.src1 < MAX_TRACKED_VREGS and const_known[inst.src1];
                    var s2_k = inst.src2 > 0 and inst.src2 < MAX_TRACKED_VREGS and const_known[inst.src2];

                    if (s1_k and s2_k) {
                        if (foldBinaryConsts(inst.op, const_val[inst.src1], const_val[inst.src2])) |res| {
                            inst.* = .{ .op = .const_int, .dest = inst.dest, .imm = res };
                            if (inst.dest > 0 and inst.dest < MAX_TRACKED_VREGS) {
                                const_known[inst.dest] = true;
                                if (dirty_n < dirty.len) {
                                    dirty[dirty_n] = inst.dest;
                                    dirty_n += 1;
                                }
                                const_val[inst.dest] = res;
                            }
                            changed = true;
                            continue;
                        }
                    }

                    // Canonicalize constant to src2 for commutative and relational ops
                    if (s1_k and !s2_k) {
                        if (isCommutative(inst.op)) {
                            const tmp = inst.src1;
                            inst.src1 = inst.src2;
                            inst.src2 = tmp;
                            s1_k = false;
                            s2_k = true;
                            changed = true;
                        } else {
                            const swapped_cmp: ?IROp = switch (inst.op) {
                                .cmp_lt => .cmp_gt,
                                .cmp_le => .cmp_ge,
                                .cmp_gt => .cmp_lt,
                                .cmp_ge => .cmp_le,
                                .ucmp_lt => .ucmp_gt,
                                .ucmp_le => .ucmp_ge,
                                .ucmp_gt => .ucmp_lt,
                                .ucmp_ge => .ucmp_le,
                                else => null,
                            };
                            if (swapped_cmp) |new_op| {
                                inst.op = new_op;
                                const tmp = inst.src1;
                                inst.src1 = inst.src2;
                                inst.src2 = tmp;
                                s1_k = false;
                                s2_k = true;
                                changed = true;
                            }
                        }
                    }

                    if (s2_k) {
                        // Read through a mutable binding: the strength-reduction
                        // rewrites below replace inst.src2 with a *shift amount*
                        // (mul by 2^k -> shl k, umod 2^k-1 -> bit_and), and the
                        // reassociation further down re-reads the constant. A
                        // stale `bv` made `(n*256)*8` fold to `n << 8` instead of
                        // `n << 11`, i.e. a silent wrong answer for any product
                        // whose last factor is a power of two.
                        var bv = const_val[inst.src2];
                        // Boolean round-trip elimination. IRGen materialises a
                        // short-circuited `and`/`or` operand as a 0/1 value and then
                        // re-tests it: `v = cmp_* a, b; w = cmp_ne v, 0`. A compare
                        // result is already 0 or 1, so `cmp_ne v, 0 == v` and
                        // `cmp_eq v, 0 == !v`. Folding these away exposes the original
                        // compare directly to its consumer, so sinkCompareToConsumer can
                        // fuse it into a jcc/cmov instead of materialising setcc+movzbq
                        // (a ~9-instruction saving per compound loop-condition test).
                        // Only folds when src1's most recent definition in THIS block is
                        // a compare, which guarantees the 0/1 invariant; the rewrite is
                        // value-exact and cannot observe a redefinition (def_inst tracks
                        // the latest def as the block is scanned).
                        if ((inst.op == .cmp_ne or inst.op == .cmp_eq) and bv == 0 and
                            inst.src1 > 0 and inst.src1 < MAX_TRACKED_VREGS and def_gen[inst.src1] == cur_gen)
                        {
                            const dii = def_inst[inst.src1];
                            if (dii < b.inst_count and b.insts[dii].dest == inst.src1 and isCmpOp(b.insts[dii].op)) {
                                if (inst.op == .cmp_ne) {
                                    inst.* = .{ .op = .copy, .dest = inst.dest, .src1 = inst.src1 };
                                } else {
                                    inst.* = .{ .op = .logic_not, .dest = inst.dest, .src1 = inst.src1 };
                                }
                                changed = true;
                                continue;
                            }
                        }
                        if ((inst.op == .add or inst.op == .sub or inst.op == .bit_or or inst.op == .bit_xor or inst.op == .shl or inst.op == .shr or inst.op == .ushr) and bv == 0) {
                            inst.* = .{ .op = .copy, .dest = inst.dest, .src1 = inst.src1 };
                            changed = true;
                            continue;
                        }
                        if ((inst.op == .mul or inst.op == .div or inst.op == .udiv) and bv == 1) {
                            inst.* = .{ .op = .copy, .dest = inst.dest, .src1 = inst.src1 };
                            changed = true;
                            continue;
                        }
                        if (inst.op == .bit_and and bv == -1) {
                            inst.* = .{ .op = .copy, .dest = inst.dest, .src1 = inst.src1 };
                            changed = true;
                            continue;
                        }
                        if (inst.op == .bit_or and bv == -1) {
                            inst.* = .{ .op = .const_int, .dest = inst.dest, .imm = -1 };
                            if (inst.dest > 0 and inst.dest < MAX_TRACKED_VREGS) {
                                const_known[inst.dest] = true;
                                if (dirty_n < dirty.len) {
                                    dirty[dirty_n] = inst.dest;
                                    dirty_n += 1;
                                }
                                const_val[inst.dest] = -1;
                            }
                            changed = true;
                            continue;
                        }
                        if (inst.op == .mul and bv == -1) {
                            inst.* = .{ .op = .neg, .dest = inst.dest, .src1 = inst.src1 };
                            changed = true;
                            continue;
                        }
                        if ((inst.op == .mul or inst.op == .bit_and or inst.op == .mod or inst.op == .umod) and
                            ((inst.op != .mod and inst.op != .umod and bv == 0) or ((inst.op == .mod or inst.op == .umod) and bv == 1)))
                        {
                            inst.* = .{ .op = .const_int, .dest = inst.dest, .imm = 0 };
                            if (inst.dest > 0 and inst.dest < MAX_TRACKED_VREGS) {
                                const_known[inst.dest] = true;
                                if (dirty_n < dirty.len) {
                                    dirty[dirty_n] = inst.dest;
                                    dirty_n += 1;
                                }
                                const_val[inst.dest] = 0;
                            }
                            changed = true;
                            continue;
                        }
                        if (inst.op == .mul and bv > 1 and (bv & (bv - 1)) == 0) {
                            const shift_amt: i64 = @intCast(@ctz(@as(u64, @bitCast(bv))));
                            if (shift_amt < 63) {
                                if (ensureBlockConst(f, b, &expr_table, &expr_count, &const_known, &const_val, &ii, shift_amt)) |sv| {
                                    inst = &b.insts[ii];
                                    inst.op = .shl;
                                    inst.src2 = sv;
                                    bv = shift_amt;
                                    changed = true;
                                }
                            }
                        }
                        // Unsigned power-of-2 mod -> bit_and (x & (2^k - 1)), div -> ushr (x >> k)
                        if (inst.op == .umod and bv > 1 and (bv & (bv - 1)) == 0) {
                            const mask: i64 = bv - 1;
                            if (ensureBlockConst(f, b, &expr_table, &expr_count, &const_known, &const_val, &ii, mask)) |mv| {
                                inst = &b.insts[ii];
                                inst.op = .bit_and;
                                inst.src2 = mv;
                                bv = mask;
                                changed = true;
                            }
                        }
                        if (inst.op == .udiv and bv > 1 and (bv & (bv - 1)) == 0) {
                            const shift_amt: i64 = @intCast(@ctz(@as(u64, @bitCast(bv))));
                            if (shift_amt < 63) {
                                if (ensureBlockConst(f, b, &expr_table, &expr_count, &const_known, &const_val, &ii, shift_amt)) |sv| {
                                    inst = &b.insts[ii];
                                    inst.op = .ushr;
                                    inst.src2 = sv;
                                    bv = shift_amt;
                                    changed = true;
                                }
                            }
                        }

                        // Associative constant reassociation: (x OP c1) OP c2 -> x OP (c1 OP c2)
                        if (inst.src1 > 0 and inst.src1 < MAX_TRACKED_VREGS and def_gen[inst.src1] == cur_gen) {
                            const dii = def_inst[inst.src1];
                            if (dii < b.inst_count and b.insts[dii].dest == inst.src1) {
                                const prev = b.insts[dii];
                                // In-place update: `x = x + c1; x = x + c2` (the shape a
                                // loop-carried counter takes after out-of-SSA destruction)
                                // means the second instruction's source ALREADY holds the
                                // first addition, so folding both constants would add c2
                                // twice per iteration. prev.src1 reading prev.dest or
                                // inst.dest is exactly the pattern this pass reads on the
                                // *next* iteration, not within this block.
                                const in_place = prev.src1 == inst.dest or prev.src1 == prev.dest or prev.dest == inst.dest;
                                if (!in_place and prev.src2 > 0 and prev.src2 < MAX_TRACKED_VREGS and const_known[prev.src2]) {
                                    const c1 = const_val[prev.src2];
                                    const c2 = bv;
                                    var folded_c: ?i64 = null;
                                    var new_op: ?IROp = null;

                                    if (inst.op == .add and prev.op == .add) {
                                        folded_c = c1 +% c2;
                                        new_op = .add;
                                    } else if (inst.op == .add and prev.op == .sub) {
                                        folded_c = c2 -% c1;
                                        new_op = .add;
                                    } else if (inst.op == .sub and prev.op == .add) {
                                        folded_c = c1 -% c2;
                                        new_op = .add;
                                    } else if (inst.op == .sub and prev.op == .sub) {
                                        folded_c = c1 +% c2;
                                        new_op = .sub;
                                    } else if (inst.op == .mul and prev.op == .mul) {
                                        folded_c = c1 *% c2;
                                        new_op = .mul;
                                    } else if (inst.op == .bit_and and prev.op == .bit_and) {
                                        folded_c = c1 & c2;
                                        new_op = .bit_and;
                                    } else if (inst.op == .bit_or and prev.op == .bit_or) {
                                        folded_c = c1 | c2;
                                        new_op = .bit_or;
                                    } else if (inst.op == .bit_xor and prev.op == .bit_xor) {
                                        folded_c = c1 ^ c2;
                                        new_op = .bit_xor;
                                    } else if (inst.op == .shl and prev.op == .shl and c1 >= 0 and c2 >= 0 and c1 + c2 < 64) {
                                        folded_c = c1 + c2;
                                        new_op = .shl;
                                    } else if (inst.op == .shr and prev.op == .shr and c1 >= 0 and c2 >= 0 and c1 + c2 < 64) {
                                        folded_c = c1 + c2;
                                        new_op = .shr;
                                    } else if (inst.op == .ushr and prev.op == .ushr and c1 >= 0 and c2 >= 0 and c1 + c2 < 64) {
                                        folded_c = c1 + c2;
                                        new_op = .ushr;
                                    }

                                    if (folded_c) |fc| {
                                        if (ensureBlockConst(f, b, &expr_table, &expr_count, &const_known, &const_val, &ii, fc)) |c_vreg| {
                                            inst = &b.insts[ii];
                                            inst.op = new_op.?;
                                            inst.src1 = prev.src1;
                                            inst.src2 = c_vreg;
                                            changed = true;
                                        }
                                    }
                                }
                            }
                        }
                    }

                    if (s1_k) {
                        const av = const_val[inst.src1];
                        if (inst.op == .sub and av == 0) {
                            inst.* = .{ .op = .neg, .dest = inst.dest, .src1 = inst.src2 };
                            changed = true;
                            continue;
                        }
                        if ((inst.op == .add or inst.op == .bit_or or inst.op == .bit_xor) and av == 0) {
                            inst.* = .{ .op = .copy, .dest = inst.dest, .src1 = inst.src2 };
                            changed = true;
                            continue;
                        }
                        if (inst.op == .mul and av == 1) {
                            inst.* = .{ .op = .copy, .dest = inst.dest, .src1 = inst.src2 };
                            changed = true;
                            continue;
                        }
                        if (inst.op == .bit_and and av == -1) {
                            inst.* = .{ .op = .copy, .dest = inst.dest, .src1 = inst.src2 };
                            changed = true;
                            continue;
                        }
                        if (inst.op == .bit_or and av == -1) {
                            inst.* = .{ .op = .const_int, .dest = inst.dest, .imm = -1 };
                            if (inst.dest > 0 and inst.dest < MAX_TRACKED_VREGS) {
                                const_known[inst.dest] = true;
                                if (dirty_n < dirty.len) {
                                    dirty[dirty_n] = inst.dest;
                                    dirty_n += 1;
                                }
                                const_val[inst.dest] = -1;
                            }
                            changed = true;
                            continue;
                        }
                        if (inst.op == .mul and av == -1) {
                            inst.* = .{ .op = .neg, .dest = inst.dest, .src1 = inst.src2 };
                            changed = true;
                            continue;
                        }
                        if ((inst.op == .mul or inst.op == .bit_and) and av == 0) {
                            inst.* = .{ .op = .const_int, .dest = inst.dest, .imm = 0 };
                            if (inst.dest > 0 and inst.dest < MAX_TRACKED_VREGS) {
                                const_known[inst.dest] = true;
                                if (dirty_n < dirty.len) {
                                    dirty[dirty_n] = inst.dest;
                                    dirty_n += 1;
                                }
                                const_val[inst.dest] = 0;
                            }
                            changed = true;
                            continue;
                        }
                        if (inst.op == .mul and av > 1 and (av & (av - 1)) == 0) {
                            const shift_amt: i64 = @intCast(@ctz(@as(u64, @bitCast(av))));
                            if (shift_amt < 63) {
                                const orig_s2 = inst.src2;
                                if (ensureBlockConst(f, b, &expr_table, &expr_count, &const_known, &const_val, &ii, shift_amt)) |sv| {
                                    inst = &b.insts[ii];
                                    inst.op = .shl;
                                    inst.src1 = orig_s2;
                                    inst.src2 = sv;
                                    changed = true;
                                }
                            }
                        }
                    }

                    if (inst.src1 == inst.src2 and inst.src1 != 0) {
                        if (inst.op == .bit_and or inst.op == .bit_or) {
                            inst.* = .{ .op = .copy, .dest = inst.dest, .src1 = inst.src1 };
                            changed = true;
                            continue;
                        }
                        const self_res: ?i64 = switch (inst.op) {
                            .sub, .bit_xor, .cmp_ne, .cmp_lt, .cmp_gt, .ucmp_lt, .ucmp_gt => 0,
                            .cmp_eq, .cmp_le, .cmp_ge, .ucmp_le, .ucmp_ge => 1,
                            else => null,
                        };
                        if (self_res) |sr| {
                            inst.* = .{ .op = .const_int, .dest = inst.dest, .imm = sr };
                            if (inst.dest > 0 and inst.dest < MAX_TRACKED_VREGS) {
                                const_known[inst.dest] = true;
                                if (dirty_n < dirty.len) {
                                    dirty[dirty_n] = inst.dest;
                                    dirty_n += 1;
                                }
                                const_val[inst.dest] = sr;
                            }
                            changed = true;
                            continue;
                        }
                    }

                    if (inst.op != .div and inst.op != .udiv and inst.op != .mod and inst.op != .umod and inst.dest > 0) {
                        var ka = inst.src1;
                        var kb = inst.src2;
                        if (isCommutative(inst.op) and ka > kb) {
                            const tmp = ka;
                            ka = kb;
                            kb = tmp;
                        }
                        for (expr_table[0..expr_count]) |ek| {
                            if (ek.op == inst.op and ek.a == ka and ek.b == kb) {
                                inst.* = .{ .op = .copy, .dest = inst.dest, .src1 = ek.vreg };
                                changed = true;
                                break;
                            }
                        } else if (expr_count < expr_table.len) {
                            expr_table[expr_count] = .{ .op = inst.op, .a = ka, .b = kb, .imm = 0, .vreg = inst.dest };
                            expr_count += 1;
                        }
                    }
                },
                .cond_jump => {
                    if (inst.src1 > 0 and inst.src1 < MAX_TRACKED_VREGS and const_known[inst.src1]) {
                        const tgt = if (const_val[inst.src1] != 0) inst.target_block else inst.alt_block;
                        inst.* = .{ .op = .jump, .target_block = tgt };
                        changed = true;
                    } else if (inst.target_block == inst.alt_block) {
                        inst.* = .{ .op = .jump, .target_block = inst.target_block };
                        changed = true;
                    }
                },
                else => {},
            }

            if (inst.dest > 0 and inst.dest < MAX_TRACKED_VREGS) {
                def_inst[inst.dest] = ii;
                def_gen[inst.dest] = cur_gen;
            }
        }
    }

    return changed;
}

/// Replace reads of a `copy` destination with the copy source.
///
/// Out-of-SSA code the register allocator sees is often a chain of trivial
/// copies (`v25 = copy v20`) because destruction has to materialise phi edges.
/// Two-address instruction selection and the constant-divisor lowering in code
/// generation both look at an operand's defining instruction, so a copy in the
/// way hides a constant divisor from them: `div v24, v25` missed the
/// magic-number path and emitted a full idiv plus guards, where `div v24, v20`
/// lowers to a multiply (this is the whole -O1 mandelbrot regression).
///
/// The rewrite is only done when the destination has exactly one definition in
/// the function, which is the ordinary non-SSA shape: with a single def, every
/// read of the destination observes the copy source's value, so replacing the
/// read cannot change behaviour.
fn propagateTrivialCopies(f: *IRFn) bool {
    var def_cnt: [MAX_TRACKED_VREGS]u16 = undefined;
    isSingleDefVregTable(f, &def_cnt);
    var copy_src: [MAX_TRACKED_VREGS]u16 = @splat(0);

    for (0..f.block_count) |bi| {
        const b = &f.blocks[bi];
        for (0..b.inst_count) |ii| {
            const inst = b.insts[ii];
            if (inst.op != .copy or inst.dest == 0 or inst.dest >= MAX_TRACKED_VREGS) continue;
            if (inst.src1 == 0 or inst.src1 >= MAX_TRACKED_VREGS or inst.src1 == inst.dest) continue;
            if (def_cnt[inst.dest] != 1) continue;
            copy_src[inst.dest] = inst.src1;
        }
    }

    // Follow chains (bounded so a malformed cycle cannot hang the pass).
    for (0..MAX_TRACKED_VREGS) |v| {
        if (copy_src[v] == 0) continue;
        var cur = copy_src[v];
        var steps: u8 = 0;
        while (cur < MAX_TRACKED_VREGS and copy_src[cur] != 0 and steps < 8) : (steps += 1) {
            cur = copy_src[cur];
        }
        copy_src[v] = cur;
    }

    var changed = false;
    for (0..f.block_count) |bi| {
        const b = &f.blocks[bi];
        for (0..b.inst_count) |ii| {
            const inst = &b.insts[ii];
            if (inst.src1 > 0 and inst.src1 < MAX_TRACKED_VREGS and copy_src[inst.src1] != 0) {
                inst.src1 = copy_src[inst.src1];
                changed = true;
            }
            if (inst.src2 > 0 and inst.src2 < MAX_TRACKED_VREGS and copy_src[inst.src2] != 0) {
                inst.src2 = copy_src[inst.src2];
                changed = true;
            }
            for (0..@min(inst.arg_count, inst.args.len)) |ai| {
                const a = inst.args[ai];
                if (a > 0 and a < MAX_TRACKED_VREGS and copy_src[a] != 0) {
                    inst.args[ai] = copy_src[a];
                    changed = true;
                }
            }
        }
    }
    return changed;
}

fn localStoreToLoadForward(f: *IRFn) bool {
    var changed = false;
    var slot_val: [256]u16 = undefined;
    var bi: u16 = 0;
    while (bi < f.block_count) : (bi += 1) {
        const b = &f.blocks[bi];
        @memset(&slot_val, 0);
        var ii: u16 = 0;
        while (ii < b.inst_count) : (ii += 1) {
            const inst = &b.insts[ii];
            switch (inst.op) {
                .store_local => {
                    if (inst.slot < slot_val.len and inst.slot < f.local_addr_taken.len and !f.local_addr_taken[inst.slot]) {
                        slot_val[inst.slot] = inst.src1;
                    }
                },
                .load_local => {
                    if (inst.slot < slot_val.len and inst.slot < f.local_addr_taken.len and !f.local_addr_taken[inst.slot]) {
                        if (slot_val[inst.slot] != 0) {
                            inst.* = .{ .op = .copy, .dest = inst.dest, .src1 = slot_val[inst.slot] };
                            changed = true;
                        } else {
                            slot_val[inst.slot] = inst.dest;
                        }
                    }
                },
                else => {},
            }
        }
    }
    return changed;
}

fn promoteEntrySingleDefSlots(f: *IRFn) bool {
    if (f.block_count == 0 or f.total_locals > 255) return false;

    var is_param: [256]bool = @splat(false);
    for (0..@min(f.param_count, f.param_slots.len)) |pi| {
        const ps = f.param_slots[pi];
        if (ps < is_param.len) is_param[ps] = true;
    }

    var store_count: [256]u32 = @splat(0);
    var def_block: [256]u16 = @splat(0);
    var def_idx: [256]u16 = @splat(0);
    var def_vreg: [256]u16 = @splat(0);

    var bi: u16 = 0;
    while (bi < f.block_count) : (bi += 1) {
        const b = &f.blocks[bi];
        var ii: u16 = 0;
        while (ii < b.inst_count) : (ii += 1) {
            const inst = b.insts[ii];
            if (inst.op == .store_local and inst.slot < 256) {
                store_count[inst.slot] += 1;
                def_block[inst.slot] = bi;
                def_idx[inst.slot] = ii;
                def_vreg[inst.slot] = inst.src1;
            }
        }
    }

    var def_count: [MAX_TRACKED_VREGS]u16 = undefined;
    isSingleDefVregTable(f, &def_count);

    var promotable: [256]bool = @splat(false);
    var slot: usize = 1;
    while (slot <= @min(f.total_locals, 255)) : (slot += 1) {
        if (!is_param[slot] and !f.local_addr_taken[slot] and store_count[slot] == 1 and
            def_block[slot] == 0 and def_vreg[slot] > 0 and def_vreg[slot] < MAX_TRACKED_VREGS and
            def_count[def_vreg[slot]] == 1)
        {
            promotable[slot] = true;
        }
    }

    const b0 = &f.blocks[0];
    var idx0: u16 = 0;
    while (idx0 < b0.inst_count) : (idx0 += 1) {
        const inst = b0.insts[idx0];
        if (inst.op == .load_local and inst.slot < 256 and promotable[inst.slot] and idx0 < def_idx[inst.slot]) {
            promotable[inst.slot] = false;
        }
    }

    var changed = false;
    bi = 0;
    while (bi < f.block_count) : (bi += 1) {
        const b = &f.blocks[bi];
        var ii: u16 = 0;
        while (ii < b.inst_count) : (ii += 1) {
            const inst = &b.insts[ii];
            if (inst.op == .load_local and inst.slot < 256 and promotable[inst.slot]) {
                inst.* = .{ .op = .copy, .dest = inst.dest, .src1 = def_vreg[inst.slot] };
                changed = true;
            }
        }
    }
    return changed;
}

fn blockHasPhis(b: *const IRBlock) bool {
    return b.inst_count > 0 and b.insts[0].op == .phi;
}

fn simplifyCFG(f: *IRFn) bool {
    if (f.block_count == 0) return false;
    var changed = false;

    // 1. Thread jumps through pure jump-only blocks (B != 0, target has no phis)
    var bi: u16 = 0;
    while (bi < f.block_count) : (bi += 1) {
        const b = &f.blocks[bi];
        if (b.inst_count == 0) continue;
        var last = &b.insts[b.inst_count - 1];
        if (last.op == .jump) {
            var tgt = last.target_block;
            var steps: u32 = 0;
            while (tgt != 0 and tgt < f.block_count and tgt != bi and steps < 16) : (steps += 1) {
                const tb = &f.blocks[tgt];
                if (tb.inst_count == 1 and tb.insts[0].op == .jump and tb.insts[0].target_block != tgt and !blockHasPhis(&f.blocks[tb.insts[0].target_block])) {
                    tgt = tb.insts[0].target_block;
                } else break;
            }
            if (tgt != last.target_block) {
                last.target_block = tgt;
                changed = true;
            }
        } else if (last.op == .cond_jump) {
            var t1 = last.target_block;
            var s1: u32 = 0;
            while (t1 != 0 and t1 < f.block_count and s1 < 16) : (s1 += 1) {
                const tb = &f.blocks[t1];
                if (tb.inst_count == 1 and tb.insts[0].op == .jump and tb.insts[0].target_block != t1 and !blockHasPhis(&f.blocks[tb.insts[0].target_block])) {
                    t1 = tb.insts[0].target_block;
                } else break;
            }
            var t2 = last.alt_block;
            var s2: u32 = 0;
            while (t2 != 0 and t2 < f.block_count and s2 < 16) : (s2 += 1) {
                const tb = &f.blocks[t2];
                if (tb.inst_count == 1 and tb.insts[0].op == .jump and tb.insts[0].target_block != t2 and !blockHasPhis(&f.blocks[tb.insts[0].target_block])) {
                    t2 = tb.insts[0].target_block;
                } else break;
            }
            if (t1 != last.target_block or t2 != last.alt_block) {
                last.target_block = t1;
                last.alt_block = t2;
                changed = true;
            }
        }
    }

    // 2. Reachability BFS from B0 & compact unreachable blocks
    var reachable: [MAX_BLOCKS_PER_FN]bool = @splat(false);
    var queue: [MAX_BLOCKS_PER_FN]u16 = undefined;
    var qh: usize = 0;
    var qt: usize = 0;
    reachable[0] = true;
    queue[qt] = 0;
    qt += 1;

    while (qh < qt) {
        const cur = queue[qh];
        qh += 1;
        const b = &f.blocks[cur];
        if (b.inst_count == 0) continue;
        const term = b.insts[b.inst_count - 1];
        if (term.op == .jump) {
            if (term.target_block < f.block_count and !reachable[term.target_block]) {
                reachable[term.target_block] = true;
                queue[qt] = term.target_block;
                qt += 1;
            }
        } else if (term.op == .cond_jump) {
            if (term.target_block < f.block_count and !reachable[term.target_block]) {
                reachable[term.target_block] = true;
                queue[qt] = term.target_block;
                qt += 1;
            }
            if (term.alt_block < f.block_count and !reachable[term.alt_block]) {
                reachable[term.alt_block] = true;
                queue[qt] = term.alt_block;
                qt += 1;
            }
        }
    }

    var remap: [MAX_BLOCKS_PER_FN]u16 = @splat(0);
    var new_count: u16 = 0;
    bi = 0;
    while (bi < f.block_count) : (bi += 1) {
        if (reachable[bi]) {
            remap[bi] = new_count;
            if (new_count != bi) {
                f.blocks[new_count] = f.blocks[bi];
                f.blocks[new_count].label = new_count;
                changed = true;
            }
            new_count += 1;
        } else {
            changed = true;
        }
    }
    f.block_count = new_count;

    // Update branch targets and phi_blocks after compaction
    bi = 0;
    while (bi < f.block_count) : (bi += 1) {
        const b = &f.blocks[bi];
        if (b.inst_count == 0) continue;
        // Strip unreachable phi predecessors and remap surviving phi_blocks
        var ii: u16 = 0;
        while (ii < b.inst_count) : (ii += 1) {
            var p = &b.insts[ii];
            if (p.op != .phi) break;
            var new_ac: u8 = 0;
            for (0..p.arg_count) |ak| {
                const old_pb = p.phi_blocks[ak];
                if (old_pb < reachable.len and reachable[old_pb]) {
                    p.args[new_ac] = p.args[ak];
                    p.phi_blocks[new_ac] = remap[old_pb];
                    new_ac += 1;
                }
            }
            p.arg_count = new_ac;
        }
        var last = &b.insts[b.inst_count - 1];
        if (last.op == .jump) {
            last.target_block = remap[last.target_block];
        } else if (last.op == .cond_jump) {
            last.target_block = remap[last.target_block];
            last.alt_block = remap[last.alt_block];
        }
    }

    // 3. Merge A -> B when A ends in jump B, in_deg[B] == 1, B != 0, and B has no phis
    var in_deg: [MAX_BLOCKS_PER_FN]u16 = @splat(0);
    bi = 0;
    while (bi < f.block_count) : (bi += 1) {
        const b = &f.blocks[bi];
        if (b.inst_count == 0) continue;
        const term = b.insts[b.inst_count - 1];
        if (term.op == .jump and term.target_block < f.block_count) {
            in_deg[term.target_block] += 1;
        } else if (term.op == .cond_jump) {
            if (term.target_block < f.block_count) in_deg[term.target_block] += 1;
            if (term.alt_block < f.block_count) in_deg[term.alt_block] += 1;
        }
    }

    bi = 0;
    while (bi < f.block_count) : (bi += 1) {
        var b = &f.blocks[bi];
        if (b.inst_count == 0) continue;
        const last = b.insts[b.inst_count - 1];
        if (last.op == .jump) {
            const tgt = last.target_block;
            if (tgt != bi and tgt != 0 and tgt < f.block_count and in_deg[tgt] == 1 and
                f.blocks[tgt].inst_count > 0 and !blockHasPhis(&f.blocks[tgt]))
            {
                const tb = &f.blocks[tgt];
                const combined: u32 = @as(u32, b.inst_count - 1) + @as(u32, tb.inst_count);
                if (combined <= MAX_INSTS_PER_BLOCK) {
                    var copy_i: u16 = 0;
                    while (copy_i < tb.inst_count) : (copy_i += 1) {
                        b.insts[b.inst_count - 1 + copy_i] = tb.insts[copy_i];
                    }
                    b.inst_count = @intCast(combined);
                    tb.inst_count = 0;
                    // Also update any phi in successors of `tgt` that named `tgt` as predecessor -> now `bi`
                    if (b.inst_count > 0) {
                        var succs: [2]u16 = undefined;
                        const sc = getSuccs(b, &succs);
                        for (0..sc) |si| {
                            if (succs[si] < f.block_count) {
                                remapPhiPred(&f.blocks[succs[si]], tgt, bi);
                            }
                        }
                    }
                    changed = true;
                }
            }
        }
    }

    return changed;
}

fn isVoidUnusedDestSafe(op: IROp) bool {
    return switch (op) {
        .call_write_byte,
        .call_write_u32,
        .call_write_u64,
        .call_free,
        .call_array_set,
        .call_array_free,
        .call_map_set,
        .call_map_del,
        .call_map_free,
        .call_memcpy,
        .call_memset,
        .call_sha256,
        .call_print,
        .call_println,
        .call_print_int,
        .call_print_float,
        .call_println_float,
        => true,
        else => false,
    };
}

fn deadCodeElimination(f: *IRFn, level: OptLevel) bool {
    var slot_read: [1024]bool = @splat(false);
    var bi: u16 = 0;
    while (bi < f.block_count) : (bi += 1) {
        const b = &f.blocks[bi];
        var ii: u16 = 0;
        while (ii < b.inst_count) : (ii += 1) {
            const inst = b.insts[ii];
            if (inst.op == .load_local or inst.op == .addr_of or inst.op == .alloca) {
                if (inst.slot < slot_read.len) slot_read[inst.slot] = true;
            }
        }
    }

    var vreg_live: [MAX_TRACKED_VREGS]bool = @splat(false);
    // Liveness of every instruction slot. A monotonic generation stamp replaces a
    // per-call `@splat(false)
    // per call, and deadCodeElimination runs a dozen times per function at -O2).
    // `gen` is bumped once per call; a slot is live exactly when it was stamped.
    const live_gen = struct {
        var counter: u32 = 0;
        var inst_live: [MAX_BLOCKS_PER_FN][MAX_INSTS_PER_BLOCK]u32 =
            @splat(@splat(0));
    };
    live_gen.counter +%= 1;
    if (live_gen.counter == 0) {
        @memset(std.mem.asBytes(&live_gen.inst_live), 0);
        live_gen.counter = 1; // 0 means "never stamped"
    }
    const cur_gen: u32 = live_gen.counter;
    const inst_live = &live_gen.inst_live;

    const markInputs = struct {
        fn call(inst: IRInst, vlive: *[MAX_TRACKED_VREGS]bool) bool {
            var added = false;
            if (inst.src1 > 0 and inst.src1 < MAX_TRACKED_VREGS and !vlive[inst.src1]) {
                vlive[inst.src1] = true;
                added = true;
            }
            if (inst.src2 > 0 and inst.src2 < MAX_TRACKED_VREGS and !vlive[inst.src2]) {
                vlive[inst.src2] = true;
                added = true;
            }
            var ai: usize = 0;
            while (ai < inst.arg_count and ai < inst.args.len) : (ai += 1) {
                const a = inst.args[ai];
                if (a > 0 and a < MAX_TRACKED_VREGS and !vlive[a]) {
                    vlive[a] = true;
                    added = true;
                }
            }
            return added;
        }
    }.call;

    // Seed roots: terminators, side-effecting instructions, and live stores
    bi = 0;
    while (bi < f.block_count) : (bi += 1) {
        const b = &f.blocks[bi];
        var ii: u16 = 0;
        while (ii < b.inst_count) : (ii += 1) {
            const inst = b.insts[ii];
            if (inst.op == .nop) continue;
            const is_dead_local_store = (level == .O2 and inst.op == .store_local and
                inst.slot < slot_read.len and
                (inst.slot >= f.local_addr_taken.len or !f.local_addr_taken[inst.slot]) and
                !slot_read[inst.slot]);
            if (is_dead_local_store) continue;
            if (inst.op.hasSideEffects() or inst.op.isTerminator() or inst.op == .store_local) {
                inst_live[bi][ii] = cur_gen;
                _ = markInputs(inst, &vreg_live);
            }
        }
    }

    // Backward liveness propagation over definitions (handles circular dead copy/phi chains)
    var prop = true;
    while (prop) {
        prop = false;
        bi = 0;
        while (bi < f.block_count) : (bi += 1) {
            const b = &f.blocks[bi];
            var ii: u16 = 0;
            while (ii < b.inst_count) : (ii += 1) {
                if (inst_live[bi][ii] == cur_gen) continue;
                const inst = b.insts[ii];
                if (inst.op == .nop) continue;
                if (inst.op == .store_local) continue;
                if (inst.dest > 0 and inst.dest < MAX_TRACKED_VREGS and vreg_live[inst.dest]) {
                    inst_live[bi][ii] = cur_gen;
                    if (markInputs(inst, &vreg_live)) prop = true;
                }
            }
        }
    }

    var changed = false;
    bi = 0;
    while (bi < f.block_count) : (bi += 1) {
        var b = &f.blocks[bi];
        var write_i: u16 = 0;
        var ii: u16 = 0;
        while (ii < b.inst_count) : (ii += 1) {
            var inst = b.insts[ii];
            if (inst_live[bi][ii] != cur_gen) {
                changed = true;
                continue;
            }
            if (inst.dest > 0 and inst.dest < MAX_TRACKED_VREGS and !vreg_live[inst.dest] and isVoidUnusedDestSafe(inst.op)) {
                inst.dest = 0;
                changed = true;
            }
            b.insts[write_i] = inst;
            write_i += 1;
        }
        b.inst_count = write_i;
    }

    return changed;
}

fn reorderBlocksRPO(f: *IRFn) bool {
    if (f.block_count <= 1 or f.block_count > MAX_BLOCKS_PER_FN) return false;
    const n: usize = f.block_count;

    var visited: [MAX_BLOCKS_PER_FN]bool = @splat(false);
    var post: [MAX_BLOCKS_PER_FN]u16 = undefined;
    var post_len: usize = 0;
    var stack_blk: [MAX_BLOCKS_PER_FN]u16 = undefined;
    var stack_si: [MAX_BLOCKS_PER_FN]u8 = undefined;

    visited[0] = true;
    stack_blk[0] = 0;
    stack_si[0] = 0;
    var sp: usize = 1;

    while (sp > 0) {
        const cur = stack_blk[sp - 1];
        const si = stack_si[sp - 1];
        var succs: [2]u16 = undefined;
        var sc: u8 = 0;
        const b = &f.blocks[cur];
        if (b.inst_count > 0) {
            const term = b.insts[b.inst_count - 1];
            if (term.op == .jump) {
                succs[0] = term.target_block;
                sc = 1;
            } else if (term.op == .cond_jump) {
                // Push alt_block first so target_block (loop body / true branch) lands earlier in RPO
                succs[0] = term.alt_block;
                succs[1] = term.target_block;
                sc = 2;
            }
        }
        if (si < sc) {
            stack_si[sp - 1] = si + 1;
            const nxt = succs[si];
            if (nxt < n and !visited[nxt]) {
                visited[nxt] = true;
                stack_blk[sp] = nxt;
                stack_si[sp] = 0;
                sp += 1;
            }
        } else {
            sp -= 1;
            post[post_len] = cur;
            post_len += 1;
        }
    }

    if (post_len == 0) return false;
    var rpo: [MAX_BLOCKS_PER_FN]u16 = undefined;
    var old_to_new: [MAX_BLOCKS_PER_FN]u16 = @splat(0);
    for (0..post_len) |i| {
        const old_b = post[post_len - 1 - i];
        rpo[i] = old_b;
        old_to_new[old_b] = @intCast(i);
    }

    var is_identity = (post_len == n);
    if (is_identity) {
        for (0..post_len) |i| {
            if (rpo[i] != @as(u16, @intCast(i))) {
                is_identity = false;
                break;
            }
        }
    }
    if (is_identity) return false;

    // Remap block references before permuting slots
    for (0..post_len) |i| {
        var b = &f.blocks[rpo[i]];
        if (b.inst_count == 0) continue;
        var ii: u16 = 0;
        while (ii < b.inst_count) : (ii += 1) {
            if (b.insts[ii].op != .phi) break;
            var p = &b.insts[ii];
            var ak: u8 = 0;
            var keep: u8 = 0;
            while (ak < p.arg_count) : (ak += 1) {
                const pb = p.phi_blocks[ak];
                if (pb < n and visited[pb]) {
                    p.args[keep] = p.args[ak];
                    p.phi_blocks[keep] = old_to_new[pb];
                    keep += 1;
                }
            }
            p.arg_count = keep;
        }
        var last = &b.insts[b.inst_count - 1];
        if (last.op == .jump and last.target_block < n) {
            last.target_block = old_to_new[last.target_block];
        } else if (last.op == .cond_jump) {
            if (last.target_block < n) last.target_block = old_to_new[last.target_block];
            if (last.alt_block < n) last.alt_block = old_to_new[last.alt_block];
        }
    }

    // In-place block permutation using a single scratch IRBlock
    var cur_at: [MAX_BLOCKS_PER_FN]u16 = undefined;
    var where_is: [MAX_BLOCKS_PER_FN]u16 = undefined;
    for (0..n) |i| {
        cur_at[i] = @intCast(i);
        where_is[i] = @intCast(i);
    }
    for (0..post_len) |dst_u| {
        const dst: u16 = @intCast(dst_u);
        const want_old = rpo[dst];
        if (cur_at[dst] != want_old) {
            const src = where_is[want_old];
            const disp_old = cur_at[dst];
            const tmp_blk = f.blocks[dst];
            f.blocks[dst] = f.blocks[src];
            f.blocks[src] = tmp_blk;
            cur_at[dst] = want_old;
            cur_at[src] = disp_old;
            where_is[want_old] = dst;
            where_is[disp_old] = src;
        }
    }
    f.block_count = @intCast(post_len);
    return true;
}

fn instReadsVreg(inst: IRInst, v: u16) bool {
    if (v == 0) return false;
    if (inst.src1 == v or inst.src2 == v) return true;
    var ai: usize = 0;
    while (ai < inst.arg_count and ai < inst.args.len) : (ai += 1) {
        if (inst.args[ai] == v) return true;
    }
    return false;
}

fn coalesceCopiesPostSSA(f: *IRFn) bool {
    var def_cnt: [MAX_TRACKED_VREGS]u16 = undefined;
    var use_cnt: [MAX_TRACKED_VREGS]u16 = @splat(0);
    isSingleDefVregTable(f, &def_cnt);

    for (0..f.block_count) |bi| {
        const b = &f.blocks[bi];
        for (0..b.inst_count) |ii| {
            const inst = b.insts[ii];
            if (inst.src1 > 0 and inst.src1 < MAX_TRACKED_VREGS) use_cnt[inst.src1] +|= 1;
            if (inst.src2 > 0 and inst.src2 < MAX_TRACKED_VREGS) use_cnt[inst.src2] +|= 1;
            for (0..@min(inst.arg_count, inst.args.len)) |ai| {
                const a = inst.args[ai];
                if (a > 0 and a < MAX_TRACKED_VREGS) use_cnt[a] +|= 1;
            }
        }
    }

    var changed = false;
    for (0..f.block_count) |bi| {
        var b = &f.blocks[bi];
        // Pass A: dst = copy src where src is single-def and single-use in this block
        var j: u16 = 0;
        while (j < b.inst_count) : (j += 1) {
            const cj = b.insts[j];
            if (cj.op != .copy or cj.dest == 0 or cj.src1 == 0 or cj.dest == cj.src1) continue;
            const dst = cj.dest;
            const src = cj.src1;
            if (src >= MAX_TRACKED_VREGS or def_cnt[src] != 1 or use_cnt[src] != 1) continue;

            var def_i: ?u16 = null;
            var k: u16 = j;
            while (k > 0) {
                k -= 1;
                if (b.insts[k].dest == src) {
                    def_i = k;
                    break;
                }
            }
            const di = def_i orelse continue;
            if (b.insts[di].op == .phi or b.insts[di].op.isTerminator()) continue;

            // Nothing may read or write `dst` between the definition and the
            // copy (otherwise those reads would see the moved value), and
            // nothing may redefine `src` in that window either: the copy reads
            // `src` at `j`, so renaming the earlier definition would leave
            // `dst` holding a value the copy never saw.
            var safe = true;
            var m: u16 = di + 1;
            while (m < j) : (m += 1) {
                const mi = b.insts[m];
                if (mi.dest == dst or mi.dest == src or instReadsVreg(mi, dst)) {
                    safe = false;
                    break;
                }
            }
            // `dst` must have exactly one definition in the function: renaming
            // turns the moved instruction into a second definition of the same
            // name, and two definitions of one name in a block have no defined
            // ordering. Relaxing this to "one definition per block" was tried
            // (it lets the loop-carried counter collapse to `i = i + 1`, which
            // in turn makes the counted-loop unroller fire) but the unroller is
            // not yet able to rename those in-place updates correctly and
            // produced wrong answers for `a = b; b = t` style swaps.
            if (safe and def_cnt[dst] != 1) safe = false;
            if (safe) {
                b.insts[di].dest = dst;
                b.insts[j].op = .nop;
                if (dst < MAX_TRACKED_VREGS) def_cnt[dst] +|= 1;
                def_cnt[src] = 0;
                use_cnt[src] = 0;
                changed = true;
            }
        }

        // Pass B: two-address chain tmp = op1(dst, a); dst = op2(tmp, b) -> dst = op1(dst, a); dst = op2(dst, b)
        var i: u16 = 0;
        while (i + 1 < b.inst_count) : (i += 1) {
            const inst0 = b.insts[i];
            if (inst0.op == .nop or inst0.op == .phi or inst0.op == .const_int or inst0.op.isTerminator()) continue;
            if (inst0.dest == 0 or inst0.dest >= MAX_TRACKED_VREGS) continue;
            const tmp = inst0.dest;
            if (def_cnt[tmp] != 1 or use_cnt[tmp] != 1) continue;

            const inst1 = b.insts[i + 1];
            if (inst1.src1 != tmp and inst1.src2 != tmp and i + 2 < b.inst_count) {
                const mid = inst1;
                const chk2 = b.insts[i + 2];
                if ((chk2.src1 == tmp or chk2.src2 == tmp) and isPureHeaderOp(mid.op) and
                    mid.dest != tmp and mid.dest != 0 and
                    inst0.src1 != mid.dest and inst0.src2 != mid.dest)
                {
                    b.insts[i] = mid;
                    b.insts[i + 1] = inst0;
                    changed = true;
                    continue;
                }
            }
            if (inst1.dest == 0 or inst1.dest == tmp) continue;
            const dst = inst1.dest;
            const is_two_addr = switch (inst1.op) {
                .add, .sub, .mul, .bit_and, .bit_or, .bit_xor, .shl, .shr, .ushr, .mod => true,
                else => false,
            };
            if (!is_two_addr) continue;
            // Writing inst0's result straight into `dst` is only valid when
            // nothing between inst0 and inst1 still needs `dst`: it is
            // overwritten early here, so those instructions would read the next
            // iteration's value. Skipping this check rewrote
            //   x = x + 1; y = x + 1; x = y + 1
            // into
            //   x = x + 1; y = x + 1; x = x + 1
            // which made an unrolled loop advance one step per repetition.
            if (def_cnt[dst] != 1) continue;
            var dst_read_between = false;
            for (i + 2..b.inst_count) |between| {
                if (instReadsVreg(b.insts[between], dst) or b.insts[between].dest == dst) {
                    dst_read_between = true;
                    break;
                }
            }
            if (dst_read_between) continue;

            if (inst1.src1 == tmp and inst1.src2 != dst) {
                b.insts[i].dest = dst;
                b.insts[i + 1].src1 = dst;
                def_cnt[tmp] = 0;
                use_cnt[tmp] = 0;
                if (dst < MAX_TRACKED_VREGS) def_cnt[dst] +|= 1;
                changed = true;
            } else if ((inst1.op == .add or inst1.op == .mul or inst1.op == .bit_and or inst1.op == .bit_or or inst1.op == .bit_xor) and
                inst1.src2 == tmp and inst1.src1 != dst)
            {
                b.insts[i].dest = dst;
                b.insts[i + 1].src1 = dst;
                b.insts[i + 1].src2 = inst1.src1;
                def_cnt[tmp] = 0;
                use_cnt[tmp] = 0;
                if (dst < MAX_TRACKED_VREGS) def_cnt[dst] +|= 1;
                changed = true;
            }
        }

        // Pass C: accumulator chain ending in dst = (tmp OP imm) OP2 tmp -> rewrite to use dst as accumulator throughout
        var ci_idx: u16 = 0;
        while (ci_idx + 1 < b.inst_count) : (ci_idx += 1) {
            const inst_shr = b.insts[ci_idx];
            const inst_xor = b.insts[ci_idx + 1];
            const is_shift = (inst_shr.op == .shr or inst_shr.op == .ushr or inst_shr.op == .shl);
            if (!is_shift) continue;
            const is_accum = (inst_xor.op == .bit_xor or inst_xor.op == .bit_or or inst_xor.op == .add);
            if (!is_accum) continue;
            if (inst_shr.dest == 0 or inst_shr.dest >= MAX_TRACKED_VREGS) continue;
            if (inst_shr.src1 == 0 or inst_shr.src1 >= MAX_TRACKED_VREGS) continue;
            const dst = inst_shr.dest;
            const tmp = inst_shr.src1;
            if (dst == tmp or inst_xor.dest != dst) continue;
            const matches_args = (inst_xor.src1 == dst and inst_xor.src2 == tmp) or
                (inst_xor.src2 == dst and inst_xor.src1 == tmp);
            if (!matches_args) continue;

            // Find first def of tmp in this block walking backwards from ci_idx
            var def_first: ?u16 = null;
            var chain_k: i32 = @as(i32, @intCast(ci_idx)) - 1;
            while (chain_k >= 0) : (chain_k -= 1) {
                const uk: u16 = @intCast(chain_k);
                if (b.insts[uk].dest == tmp) {
                    def_first = uk;
                } else if (def_first != null) {
                    // Reached an instruction before the contiguous defs of tmp
                    break;
                }
            }
            const df = def_first orelse continue;

            // Verify first instruction in chain reads dst, and dst is not modified between df+1 and ci_idx
            const first_inst = b.insts[df];
            const reads_dst = (first_inst.src1 == dst or first_inst.src2 == dst);
            if (!reads_dst) continue;
            if (first_inst.src2 == dst and first_inst.src1 != dst) {
                const is_comm = (first_inst.op == .add or first_inst.op == .mul or first_inst.op == .bit_and or
                    first_inst.op == .bit_or or first_inst.op == .bit_xor);
                if (!is_comm) continue;
            }

            var dst_safe = true;
            for (df + 1..ci_idx) |chk_k| {
                const ik = b.insts[chk_k];
                if (ik.dest == dst or instReadsVreg(ik, dst)) {
                    dst_safe = false;
                    break;
                }
            }
            if (!dst_safe) continue;

            if (f.vreg_count >= MAX_TRACKED_VREGS - 2) continue;
            const fresh_v = f.vreg_count;
            f.vreg_count += 1;

            // Rewrite first instruction
            if (b.insts[df].src2 == dst and b.insts[df].src1 != dst) {
                b.insts[df].src2 = b.insts[df].src1;
                b.insts[df].src1 = dst;
            }
            b.insts[df].dest = dst;

            // Rewrite intermediate instructions
            for (df + 1..ci_idx) |rk| {
                if (b.insts[rk].dest == tmp) b.insts[rk].dest = dst;
                if (b.insts[rk].src1 == tmp) b.insts[rk].src1 = dst;
                if (b.insts[rk].src2 == tmp) b.insts[rk].src2 = dst;
            }

            // Rewrite shift and xor instructions
            b.insts[ci_idx].dest = fresh_v;
            b.insts[ci_idx].src1 = dst;
            b.insts[ci_idx + 1].dest = dst;
            b.insts[ci_idx + 1].src1 = dst;
            b.insts[ci_idx + 1].src2 = fresh_v;
            changed = true;
        }

        // Pass D: XOR-shift reassociation
        //   [k]   tmp_s = (shr|ushr|shl) x, shift
        //   [k+1] tmp_x = bit_xor (tmp_s, x)
        //   ... optional mid_inst defining y
        //   [m]   dst = bit_xor (tmp_x, y)
        // -> (y ^ (x ^ (x >> shift))) == ((x >> shift) ^ (y ^ x))
        var di_idx: u16 = 0;
        while (di_idx + 2 < b.inst_count) : (di_idx += 1) {
            const inst_shr = b.insts[di_idx];
            const is_shift = (inst_shr.op == .shr or inst_shr.op == .ushr or inst_shr.op == .shl);
            if (!is_shift) continue;
            if (inst_shr.dest == 0 or inst_shr.dest >= MAX_TRACKED_VREGS) continue;
            if (inst_shr.src1 == 0 or inst_shr.src1 >= MAX_TRACKED_VREGS) continue;
            const tmp_s = inst_shr.dest;
            const x = inst_shr.src1;
            const shift = inst_shr.src2;
            if (tmp_s == x) continue;

            const inst_xor1 = b.insts[di_idx + 1];
            if (inst_xor1.op != .bit_xor) continue;
            if (inst_xor1.dest == 0 or inst_xor1.dest >= MAX_TRACKED_VREGS) continue;
            const tmp_x = inst_xor1.dest;
            if (tmp_x == x) continue;
            const matches1 = (inst_xor1.src1 == tmp_s and inst_xor1.src2 == x) or
                (inst_xor1.src2 == tmp_s and inst_xor1.src1 == x);
            if (!matches1) continue;

            const exp_defs: u16 = if (tmp_x == tmp_s) 2 else 1;
            const exp_uses: u16 = if (tmp_x == tmp_s) 2 else 1;
            if (def_cnt[tmp_s] != exp_defs or use_cnt[tmp_s] != exp_uses) continue;
            if (def_cnt[tmp_x] != exp_defs or use_cnt[tmp_x] != exp_uses) continue;

            // Search for inst_xor2 at m in di_idx + 2 .. min(di_idx + 4, b.inst_count)
            var m_opt: ?u16 = null;
            var y_opt: ?u16 = null;
            var search_m: u16 = di_idx + 2;
            const search_limit = @min(di_idx + 4, b.inst_count);
            while (search_m < search_limit) : (search_m += 1) {
                const im = b.insts[search_m];
                if (im.op == .bit_xor) {
                    if (im.src1 == tmp_x and im.src2 != tmp_x and im.src2 != tmp_s) {
                        m_opt = search_m;
                        y_opt = im.src2;
                        break;
                    } else if (im.src2 == tmp_x and im.src1 != tmp_x and im.src1 != tmp_s) {
                        m_opt = search_m;
                        y_opt = im.src1;
                        break;
                    }
                }
            }
            const m = m_opt orelse continue;
            const y = y_opt orelse continue;
            if (y == 0 or y >= MAX_TRACKED_VREGS or y == x) continue;
            const dst = b.insts[m].dest;
            if (dst == 0 or dst >= MAX_TRACKED_VREGS) continue;

            // Verify x is not modified between di_idx and m
            var x_safe = true;
            for (di_idx..m + 1) |chk_k| {
                if (b.insts[chk_k].dest == x) {
                    x_safe = false;
                    break;
                }
            }
            if (!x_safe) continue;
            if (f.vreg_count >= MAX_TRACKED_VREGS - 4) continue;

            if (m == di_idx + 2) {
                const fresh_s = f.vreg_count;
                f.vreg_count += 1;
                b.insts[di_idx] = .{ .op = .bit_xor, .dest = tmp_x, .src1 = y, .src2 = x };
                b.insts[di_idx + 1] = .{ .op = inst_shr.op, .dest = fresh_s, .src1 = x, .src2 = shift };
                b.insts[di_idx + 2] = .{ .op = .bit_xor, .dest = dst, .src1 = fresh_s, .src2 = tmp_x };
                def_cnt[tmp_x] = 1;
                use_cnt[tmp_x] = 1;
                if (fresh_s < MAX_TRACKED_VREGS) {
                    def_cnt[fresh_s] = 1;
                    use_cnt[fresh_s] = 1;
                }
                changed = true;
            } else if (m == di_idx + 3) {
                const mid_inst = b.insts[di_idx + 2];
                if (mid_inst.dest != y) continue;
                if (!isPureHeaderOp(mid_inst.op)) continue;
                if (mid_inst.dest == x or mid_inst.dest == shift) continue;
                if (mid_inst.src1 == tmp_s or mid_inst.src1 == tmp_x or
                    mid_inst.src2 == tmp_s or mid_inst.src2 == tmp_x) continue;

                const fresh_s = f.vreg_count;
                f.vreg_count += 1;
                b.insts[di_idx] = mid_inst;
                b.insts[di_idx + 1] = .{ .op = .bit_xor, .dest = tmp_x, .src1 = y, .src2 = x };
                b.insts[di_idx + 2] = .{ .op = inst_shr.op, .dest = fresh_s, .src1 = x, .src2 = shift };
                b.insts[di_idx + 3] = .{ .op = .bit_xor, .dest = dst, .src1 = fresh_s, .src2 = tmp_x };
                def_cnt[tmp_x] = 1;
                use_cnt[tmp_x] = 1;
                if (fresh_s < MAX_TRACKED_VREGS) {
                    def_cnt[fresh_s] = 1;
                    use_cnt[fresh_s] = 1;
                }
                changed = true;
            }
        }

        if (changed) {
            var wi: u16 = 0;
            for (0..b.inst_count) |ri| {
                if (b.insts[ri].op != .nop) {
                    b.insts[wi] = b.insts[ri];
                    wi += 1;
                }
            }
            b.inst_count = wi;
        }
    }

    return changed;
}

fn isPureHeaderOp(op: IROp) bool {
    return switch (op) {
        .const_int,
        .copy,
        .add,
        .sub,
        .mul,
        .neg,
        .bit_and,
        .bit_or,
        .bit_xor,
        .bit_not,
        .logic_not,
        .shl,
        .shr,
        .ushr,
        // `mod`/`umod` BURADA DEĞİL. Bunlar `isPureHeaderOp`'un amaçladığı
        // "koşul bloğunun ucuz önsözü" değil, gerçek iş yapan bölmelerdir.
        // Listeye girdiklerinde loop rotasyonu onları koşul bloğuna taşıyor
        // ve aynı vreg'i yeniden tanımlatarak gövdedeki okumayı bozuyordu:
        //   let t = x % y; x = y; y = t
        // -O2'de `mod` gövde-öncesine taşınıp `gcd(24,18)` 6 yerine 18
        // dönüyordu. Ölçüldü; -O1 doğruydu.
        .select,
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
        => true,
        else => false,
    };
}

fn rotateLoops(f: *IRFn) bool {
    if (f.block_count < 2 or f.block_count > 128) return false;
    var cfg: CFGInfo = undefined;
    buildCFGInfo(f, &cfg);

    var changed = false;
    var h_u: usize = 1;
    while (h_u < f.block_count) : (h_u += 1) {
        const h: u16 = @intCast(h_u);
        const hb = &f.blocks[h];
        if (hb.inst_count < 2 or hb.inst_count > 8) continue;
        const term = hb.insts[hb.inst_count - 1];
        if (term.op != .cond_jump or term.target_block == term.alt_block or
            term.target_block == h or term.alt_block == h or
            term.target_block >= f.block_count or term.alt_block >= f.block_count) continue;

        var header_pure = true;
        for (0..hb.inst_count - 1) |ii| {
            if (!isPureHeaderOp(hb.insts[ii].op)) {
                header_pure = false;
                break;
            }
        }
        if (!header_pure) continue;

        // Collect all natural loop blocks reaching any backedge u -> h where h dom u
        var in_loop: u128 = @as(u128, 1) << @intCast(h);
        var has_backedge = false;
        for (0..cfg.pred_cnt[h]) |pi| {
            const u = cfg.preds[h][pi];
            if (u < f.block_count and dominates(&cfg, h, u)) {
                has_backedge = true;
                in_loop |= @as(u128, 1) << @intCast(u);
                if (u != h) {
                    var work: [MAX_BLOCKS_PER_FN]u16 = undefined;
                    work[0] = u;
                    var wlen: usize = 1;
                    while (wlen > 0) {
                        wlen -= 1;
                        const cur = work[wlen];
                        for (0..cfg.pred_cnt[cur]) |ppi| {
                            const pp = cfg.preds[cur][ppi];
                            if ((in_loop & (@as(u128, 1) << @intCast(pp))) == 0) {
                                in_loop |= @as(u128, 1) << @intCast(pp);
                                work[wlen] = pp;
                                wlen += 1;
                            }
                        }
                    }
                }
            }
        }
        if (!has_backedge) continue;

        // Ensure one branch goes into the loop and the other exits the loop
        const t_in = (in_loop & (@as(u128, 1) << @intCast(term.target_block))) != 0;
        const a_in = (in_loop & (@as(u128, 1) << @intCast(term.alt_block))) != 0;
        if (t_in == a_in) continue;

        // Every predecessor of `h` (outside and inside loop) must end in unconditional `jump h` and fit copied header
        if (cfg.pred_cnt[h] == 0 or cfg.pred_cnt[h] > 4) continue;
        var all_preds_ok = true;
        for (0..cfg.pred_cnt[h]) |pi| {
            const p = cfg.preds[h][pi];
            if (p >= f.block_count or p == h) {
                all_preds_ok = false;
                break;
            }
            const pb = &f.blocks[p];
            if (pb.inst_count == 0 or pb.insts[pb.inst_count - 1].op != .jump or pb.insts[pb.inst_count - 1].target_block != h) {
                all_preds_ok = false;
                break;
            }
            if (@as(u32, pb.inst_count - 1) + @as(u32, hb.inst_count) > MAX_INSTS_PER_BLOCK) {
                all_preds_ok = false;
                break;
            }
        }
        if (!all_preds_ok) continue;

        // Find vregs defined in `h` that are ONLY read inside `h` (so cloning them gets fresh single-def vregs)
        var def_in_h: [MAX_TRACKED_VREGS]bool = @splat(false);
        var used_outside_h: [MAX_TRACKED_VREGS]bool = @splat(false);
        for (0..hb.inst_count) |hi| {
            const d = hb.insts[hi].dest;
            if (d > 0 and d < MAX_TRACKED_VREGS) def_in_h[d] = true;
        }
        for (0..f.block_count) |obi| {
            if (obi == h) continue;
            const ob = &f.blocks[obi];
            for (0..ob.inst_count) |oii| {
                const oi = ob.insts[oii];
                if (oi.src1 > 0 and oi.src1 < MAX_TRACKED_VREGS and def_in_h[oi.src1]) used_outside_h[oi.src1] = true;
                if (oi.src2 > 0 and oi.src2 < MAX_TRACKED_VREGS and def_in_h[oi.src2]) used_outside_h[oi.src2] = true;
                for (0..@min(oi.arg_count, oi.args.len)) |ai| {
                    const a = oi.args[ai];
                    if (a > 0 and a < MAX_TRACKED_VREGS and def_in_h[a]) used_outside_h[a] = true;
                }
            }
        }

        // Replace `jump h` in every predecessor with a copy of header `h`
        const hdr_copy = hb.*;
        for (0..cfg.pred_cnt[h]) |pi| {
            const p = cfg.preds[h][pi];
            var pb = &f.blocks[p];
            const base: u16 = pb.inst_count - 1;
            var local_remap: [MAX_TRACKED_VREGS]u16 = @splat(0);
            for (0..hdr_copy.inst_count) |hi| {
                var ni = hdr_copy.insts[hi];
                if (ni.src1 > 0 and ni.src1 < MAX_TRACKED_VREGS and local_remap[ni.src1] != 0) ni.src1 = local_remap[ni.src1];
                if (ni.src2 > 0 and ni.src2 < MAX_TRACKED_VREGS and local_remap[ni.src2] != 0) ni.src2 = local_remap[ni.src2];
                for (0..@min(ni.arg_count, ni.args.len)) |ai| {
                    const a = ni.args[ai];
                    if (a > 0 and a < MAX_TRACKED_VREGS and local_remap[a] != 0) ni.args[ai] = local_remap[a];
                }
                if (pi > 0 and ni.dest > 0 and ni.dest < MAX_TRACKED_VREGS and
                    def_in_h[ni.dest] and !used_outside_h[ni.dest] and f.vreg_count < MAX_TRACKED_VREGS)
                {
                    const fv = f.vreg_count;
                    f.vreg_count += 1;
                    local_remap[ni.dest] = fv;
                    ni.dest = fv;
                }
                pb.insts[base + hi] = ni;
            }
            pb.inst_count = base + hdr_copy.inst_count;
        }
        changed = true;
        // Rebuild CFG before rotating further headers
        buildCFGInfo(f, &cfg);
    }

    return changed;
}

// ════════════════════════════════════════════════════════════════════════
// SCALAR EVOLUTION — close-form the linear accumulators of a counted loop
//
// `while i < n { a0 += i + b; a1 -= i + b; a3 += (i + b) * 5; i += 1 }`
// carries three accumulators whose per-iteration addend is an affine function
// of the induction variable. gcc's scalar evolution recognises this and folds
// each accumulator into a closed form evaluated once after the loop -
// Σ_{k=0}^{N-1} (a·(ivinit+k) + B) = a·(N·ivinit + N(N-1)/2) + B·N - so the hot loop
// stops carrying them at all. On arith_bench's k_imul that is the difference
// between a six-instruction body and gcc's three.
//
// This pass does the same, very conservatively. It only fires on a natural
// single-exit counted loop whose header holds the `cmp_lt`/`cmp_le iv, limit`
// and whose induction variable steps by exactly +1, and only on an accumulator
// that (a) is a header phi initialised in the preheader, (b) is updated once
// per iteration by `acc = acc ± expr` with `expr` affine in `iv`, (c) is read
// nowhere else inside the loop, and (d) has its update result feeding only the
// phi. `expr` affine means it reduces to a·iv + c + Σ coeff·inv over loop-
// invariant leaves; a multiply is only allowed by a known constant, so i*i or a
// load or a call in the addend bails out. The non-linear recurrence
// `a2 = a2*3 + t` is deliberately left in the loop - it has no closed form.
//
// OVERFLOW. The accumulator wraps mod 2^64 every iteration, so the closed form
// must too. Addition and multiplication are ring homomorphisms mod 2^64, so the
// only hazard is the division in N(N-1)/2: computing N(N-1) first and halving
// loses the top bit when the product overflows. N and N-1 are consecutive, so
// one is even and the half is exact - the pass evaluates it as
// (N>>1)·(N-1) + (N&1)·((N-1)>>1), which equals N(N-1)/2 for every N and never
// overflows before the halving. N is clamped to max(0, limit-ivinit[+1]) so a loop
// that never runs leaves the accumulator at its initial value.
const SCEV_MAX_INV = 4;

const Affine = struct {
    a: i64 = 0, // coefficient of the induction variable
    c: i64 = 0, // constant term
    nv: u8 = 0, // number of loop-invariant vreg terms
    vv: [SCEV_MAX_INV]u16 = @splat(0),
    vc: [SCEV_MAX_INV]i64 = @splat(0),
};

const ScevCtx = struct {
    f: *const IRFn,
    iv: u16,
    in_loop: u128,
    const_known: *const [MAX_TRACKED_VREGS]bool,
    const_val: *const [MAX_TRACKED_VREGS]i64,
    def_blk: *const [MAX_TRACKED_VREGS]i32,
    def_idx: *const [MAX_TRACKED_VREGS]i32,
};

fn affineAddTerm(af: *Affine, v: u16, coeff: i64) bool {
    if (coeff == 0) return true;
    var k: usize = 0;
    while (k < af.nv) : (k += 1) {
        if (af.vv[k] == v) {
            af.vc[k] = af.vc[k] +% coeff;
            if (af.vc[k] == 0) {
                af.nv -= 1;
                af.vv[k] = af.vv[af.nv];
                af.vc[k] = af.vc[af.nv];
            }
            return true;
        }
    }
    if (af.nv >= SCEV_MAX_INV) return false;
    af.vv[af.nv] = v;
    af.vc[af.nv] = coeff;
    af.nv += 1;
    return true;
}

fn analyzeAffine(ctx: *const ScevCtx, v: u16, depth: u8) ?Affine {
    if (v == 0 or v >= MAX_TRACKED_VREGS) return null;
    if (depth > 24) return null;
    if (v == ctx.iv) return Affine{ .a = 1 };
    if (ctx.const_known[v]) return Affine{ .c = ctx.const_val[v] };
    const db = ctx.def_blk[v];
    if (db < 0 or db >= @as(i32, @intCast(ctx.f.block_count))) return null;
    const dbu: usize = @intCast(db);
    const inloop = (ctx.in_loop & (@as(u128, 1) << @intCast(dbu))) != 0;
    if (!inloop) {
        var af = Affine{};
        if (!affineAddTerm(&af, v, 1)) return null;
        return af;
    }
    const di = ctx.def_idx[v];
    if (di < 0) return null;
    const inst = ctx.f.blocks[dbu].insts[@intCast(di)];
    if (inst.dest != v) return null;
    switch (inst.op) {
        .copy => return analyzeAffine(ctx, inst.src1, depth + 1),
        .add, .sub => {
            const x = analyzeAffine(ctx, inst.src1, depth + 1) orelse return null;
            const y = analyzeAffine(ctx, inst.src2, depth + 1) orelse return null;
            const sgn: i64 = if (inst.op == .add) 1 else -1;
            var af = Affine{};
            af.a = x.a +% sgn *% y.a;
            af.c = x.c +% sgn *% y.c;
            var i: usize = 0;
            while (i < x.nv) : (i += 1) {
                if (!affineAddTerm(&af, x.vv[i], x.vc[i])) return null;
            }
            i = 0;
            while (i < y.nv) : (i += 1) {
                if (!affineAddTerm(&af, y.vv[i], sgn *% y.vc[i])) return null;
            }
            return af;
        },
        .mul => {
            var kk: i64 = 0;
            var other: u16 = 0;
            if (inst.src2 > 0 and inst.src2 < MAX_TRACKED_VREGS and ctx.const_known[inst.src2]) {
                kk = ctx.const_val[inst.src2];
                other = inst.src1;
            } else if (inst.src1 > 0 and inst.src1 < MAX_TRACKED_VREGS and ctx.const_known[inst.src1]) {
                kk = ctx.const_val[inst.src1];
                other = inst.src2;
            } else return null;
            const x = analyzeAffine(ctx, other, depth + 1) orelse return null;
            var af = Affine{};
            af.a = x.a *% kk;
            af.c = x.c *% kk;
            var i: usize = 0;
            while (i < x.nv) : (i += 1) {
                if (!affineAddTerm(&af, x.vv[i], x.vc[i] *% kk)) return null;
            }
            return af;
        },
        else => return null,
    }
}

/// Appends the closed-form instructions to a buffer, to be prepended to the
/// loop's unique exit block in order. New vregs are taken from the function.
const ScevEmit = struct {
    f: *IRFn,
    buf: [192]IRInst = undefined,
    n: usize = 0,

    fn ok(self: *const ScevEmit, need: usize) bool {
        return self.n + need <= self.buf.len and self.f.vreg_count + need + 8 < MAX_TRACKED_VREGS;
    }
    fn vreg(self: *ScevEmit) u16 {
        const v: u16 = @intCast(self.f.vreg_count);
        self.f.vreg_count += 1;
        return v;
    }
    fn bin(self: *ScevEmit, op: IROp, s1: u16, s2: u16) u16 {
        const d = self.vreg();
        self.buf[self.n] = .{ .op = op, .dest = d, .src1 = s1, .src2 = s2 };
        self.n += 1;
        return d;
    }
    fn konst(self: *ScevEmit, val: i64) u16 {
        const d = self.vreg();
        self.buf[self.n] = .{ .op = .const_int, .dest = d, .imm = val };
        self.n += 1;
        return d;
    }
    fn sel(self: *ScevEmit, cond: u16, tv: u16, fv: u16) u16 {
        const d = self.vreg();
        self.buf[self.n] = .{ .op = .select, .dest = d, .src1 = cond, .src2 = tv, .arg_count = 1 };
        self.buf[self.n].args[0] = fv;
        self.n += 1;
        return d;
    }
};

fn scalarEvolutionClosedForm(f: *IRFn) bool {
    if ((util.getEnv("LIR_NO_SCEV") != null)) return false;
    var changed = false;
    var outer: u32 = 0;
    while (outer < 8) : (outer += 1) {
        if (f.block_count < 2 or f.block_count > 128) break;
        if (f.vreg_count + 96 >= MAX_TRACKED_VREGS) break;
        var cfg: CFGInfo = undefined;
        buildCFGInfo(f, &cfg);
        if (cfg.pred_overflow) break;
        var def_count: [MAX_TRACKED_VREGS]u16 = undefined;
        isSingleDefVregTable(f, &def_count);
        var const_known: [MAX_TRACKED_VREGS]bool = @splat(false);
        var const_val: [MAX_TRACKED_VREGS]i64 = @splat(0);
        var def_blk: [MAX_TRACKED_VREGS]i32 = @splat(-1);
        var def_idx: [MAX_TRACKED_VREGS]i32 = @splat(-1);
        for (0..f.block_count) |bi| {
            for (0..f.blocks[bi].inst_count) |ii| {
                const inst = f.blocks[bi].insts[ii];
                const d = inst.dest;
                if (d > 0 and d < MAX_TRACKED_VREGS and def_count[d] == 1 and inst.op != .phi) {
                    def_blk[d] = @intCast(bi);
                    def_idx[d] = @intCast(ii);
                    if (inst.op == .const_int) {
                        const_known[d] = true;
                        const_val[d] = inst.imm;
                    }
                }
            }
        }
        var did = false;
        for (0..f.block_count) |u_usize| {
            if (did) break;
            const u: u16 = @intCast(u_usize);
            var succs: [2]u16 = undefined;
            const sc = getSuccs(&f.blocks[u], &succs);
            for (0..sc) |si| {
                const h = succs[si];
                if (h >= f.block_count or !dominates(&cfg, h, u)) continue;
                if (scevTransformLoop(f, h, u, &cfg, &def_count, &const_known, &const_val, &def_blk, &def_idx)) {
                    did = true;
                    changed = true;
                }
                if (did) break;
            }
        }
        if (!did) break;
    }
    return changed;
}

fn scevTransformLoop(
    f: *IRFn,
    h: u16,
    u: u16,
    cfg: *const CFGInfo,
    def_count: *const [MAX_TRACKED_VREGS]u16,
    const_known: *const [MAX_TRACKED_VREGS]bool,
    const_val: *const [MAX_TRACKED_VREGS]i64,
    def_blk: *const [MAX_TRACKED_VREGS]i32,
    def_idx: *const [MAX_TRACKED_VREGS]i32,
) bool {
    // Natural loop blocks via reverse DFS from the latch stopping at the header.
    var in_loop: u128 = (@as(u128, 1) << @intCast(h)) | (@as(u128, 1) << @intCast(u));
    var work: [MAX_BLOCKS_PER_FN]u16 = undefined;
    var wlen: usize = 0;
    if (u != h) {
        work[0] = u;
        wlen = 1;
    }
    while (wlen > 0) {
        wlen -= 1;
        const cur = work[wlen];
        for (0..cfg.pred_cnt[cur]) |pi| {
            const p = cfg.preds[cur][pi];
            if ((in_loop & (@as(u128, 1) << @intCast(p))) == 0) {
                in_loop |= (@as(u128, 1) << @intCast(p));
                work[wlen] = p;
                wlen += 1;
            }
        }
    }
    // Unique non-loop preheader ending in `jump h`.
    var non_loop_preds: u16 = 0;
    var preheader: u16 = 0xFFFF;
    for (0..cfg.pred_cnt[h]) |pi| {
        const p = cfg.preds[h][pi];
        if ((in_loop & (@as(u128, 1) << @intCast(p))) == 0) {
            non_loop_preds += 1;
            preheader = p;
        }
    }
    if (non_loop_preds != 1 or preheader >= f.block_count) return false;
    const pb = &f.blocks[preheader];
    if (pb.inst_count == 0) return false;
    if (pb.insts[pb.inst_count - 1].op != .jump or pb.insts[pb.inst_count - 1].target_block != h) return false;

    const hb = &f.blocks[h];
    if (hb.inst_count < 2) return false;
    const hterm = hb.insts[hb.inst_count - 1];
    if (hterm.op != .cond_jump) return false;
    const hcmp = hb.insts[hb.inst_count - 2];
    if ((hcmp.op != .cmp_lt and hcmp.op != .cmp_le) or hcmp.dest == 0 or hcmp.dest != hterm.src1) return false;
    const cmp_le = hcmp.op == .cmp_le;
    // Exactly one continue target (in loop) and one exit target (out of loop).
    var exit_b: u16 = 0xFFFF;
    var cont_b: u16 = 0xFFFF;
    for ([2]u16{ hterm.target_block, hterm.alt_block }) |tb| {
        if (tb >= f.block_count) return false;
        if ((in_loop & (@as(u128, 1) << @intCast(tb))) != 0) {
            if (cont_b != 0xFFFF) return false;
            cont_b = tb;
        } else {
            if (exit_b != 0xFFFF) return false;
            exit_b = tb;
        }
    }
    if (exit_b == 0xFFFF or cont_b == 0xFFFF) return false;
    // No other loop block may exit: every non-header loop block ends in a jump
    // to another loop block (so the iteration count is exactly N).
    var bi_chk: usize = 0;
    while (bi_chk < f.block_count) : (bi_chk += 1) {
        if ((in_loop & (@as(u128, 1) << @intCast(bi_chk))) == 0) continue;
        if (bi_chk == h) continue;
        const blk = &f.blocks[bi_chk];
        if (blk.inst_count == 0) return false;
        const t = blk.insts[blk.inst_count - 1];
        if (t.op != .jump or t.target_block >= f.block_count) return false;
        if ((in_loop & (@as(u128, 1) << @intCast(t.target_block))) == 0) return false;
    }

    // Induction variable: a header phi stepped by +1 in the latch, compared
    // `iv <(=) limit` with both ivinit and limit loop-invariant.
    var iv: u16 = 0;
    var ivinit: u16 = 0;
    for (0..hb.inst_count) |ii| {
        const inst = hb.insts[ii];
        if (inst.op != .phi or inst.arg_count != 2) continue;
        var got_pre = false;
        var got_lat = false;
        var pre_v: u16 = 0;
        var lat_v: u16 = 0;
        for (0..2) |k| {
            if (inst.phi_blocks[k] == preheader) {
                got_pre = true;
                pre_v = inst.args[k];
            } else if (inst.phi_blocks[k] == u) {
                got_lat = true;
                lat_v = inst.args[k];
            }
        }
        if (!got_pre or !got_lat) continue;
        if (lat_v == 0 or lat_v >= MAX_TRACKED_VREGS) continue;
        if (def_blk[lat_v] < 0 or @as(u32, @intCast(def_blk[lat_v])) != u) continue;
        const li = f.blocks[u].insts[@intCast(def_idx[lat_v])];
        if (li.op != .add or li.dest != lat_v) continue;
        var step_ok = false;
        if (li.src1 == inst.dest and li.src2 < MAX_TRACKED_VREGS and const_known[li.src2] and const_val[li.src2] == 1) step_ok = true;
        if (li.src2 == inst.dest and li.src1 < MAX_TRACKED_VREGS and const_known[li.src1] and const_val[li.src1] == 1) step_ok = true;
        if (!step_ok) continue;
        if (hcmp.src1 != inst.dest) continue;
        const lim = hcmp.src2;
        if (lim == 0 or lim == inst.dest or lim >= MAX_TRACKED_VREGS) continue;
        if (def_blk[lim] < 0) continue;
        if ((in_loop & (@as(u128, 1) << @intCast(def_blk[lim]))) != 0) continue;
        if (pre_v == 0 or pre_v >= MAX_TRACKED_VREGS) continue;
        if (def_blk[pre_v] < 0) continue;
        if ((in_loop & (@as(u128, 1) << @intCast(def_blk[pre_v]))) != 0) continue;
        iv = inst.dest;
        ivinit = pre_v;
        break;
    }
    if (iv == 0) return false;
    const limit = hcmp.src2;

    var ctx = ScevCtx{
        .f = f,
        .iv = iv,
        .in_loop = in_loop,
        .const_known = const_known,
        .const_val = const_val,
        .def_blk = def_blk,
        .def_idx = def_idx,
    };

    // Collect candidate accumulators.
    var acc_phi: [8]u16 = undefined;
    var acc_init: [8]u16 = undefined;
    var acc_next: [8]u16 = undefined;
    var acc_next_blk: [8]u16 = undefined;
    var acc_is_sub: [8]bool = undefined;
    var acc_aff: [8]Affine = undefined;
    var acc_phi_idx: [8]u16 = undefined;
    var nacc: usize = 0;
    for (0..hb.inst_count) |ii| {
        if (nacc >= acc_phi.len) break;
        const inst = hb.insts[ii];
        if (inst.op != .phi or inst.arg_count != 2) continue;
        const acc = inst.dest;
        if (acc == 0 or acc == iv) continue;
        var got_pre = false;
        var got_lat = false;
        var pre_v: u16 = 0;
        var lat_v: u16 = 0;
        for (0..2) |k| {
            if (inst.phi_blocks[k] == preheader) {
                got_pre = true;
                pre_v = inst.args[k];
            } else if (inst.phi_blocks[k] == u) {
                got_lat = true;
                lat_v = inst.args[k];
            }
        }
        if (!got_pre or !got_lat) continue;
        if (pre_v == 0 or pre_v >= MAX_TRACKED_VREGS or def_blk[pre_v] < 0) continue;
        if ((in_loop & (@as(u128, 1) << @intCast(def_blk[pre_v]))) != 0) continue; // init invariant
        if (lat_v == 0 or lat_v >= MAX_TRACKED_VREGS or def_blk[lat_v] < 0) continue;
        if ((in_loop & (@as(u128, 1) << @intCast(def_blk[lat_v]))) == 0) continue; // next defined in loop
        const nb: usize = @intCast(def_blk[lat_v]);
        const ni = f.blocks[nb].insts[@intCast(def_idx[lat_v])];
        if (ni.dest != lat_v) continue;
        var is_sub = false;
        var expr: u16 = 0;
        if (ni.op == .add and (ni.src1 == acc or ni.src2 == acc)) {
            expr = if (ni.src1 == acc) ni.src2 else ni.src1;
        } else if (ni.op == .sub and ni.src1 == acc) {
            expr = ni.src2;
            is_sub = true;
        } else continue;
        if (expr == 0 or expr == acc) continue;
        // `acc` must be read nowhere else in the loop, and `lat_v` only by the phi.
        var safe = true;
        var bj: usize = 0;
        while (bj < f.block_count) : (bj += 1) {
            if (!safe) break;
            if ((in_loop & (@as(u128, 1) << @intCast(bj))) == 0) continue;
            for (0..f.blocks[bj].inst_count) |kk| {
                const o = f.blocks[bj].insts[kk];
                const is_phi_acc = (bj == h and kk == ii);
                const is_next = (o.dest == lat_v);
                if (is_phi_acc or is_next) continue;
                if (instReadsVreg(o, acc)) {
                    safe = false;
                    break;
                }
            }
        }
        if (!safe) continue;
        // lat_v used only by the phi (whole function), and single-def.
        if (def_count[lat_v] != 1) continue;
        var lat_uses: u16 = 0;
        var bj2: usize = 0;
        while (bj2 < f.block_count) : (bj2 += 1) {
            for (0..f.blocks[bj2].inst_count) |kk| {
                if (instReadsVreg(f.blocks[bj2].insts[kk], lat_v)) lat_uses += 1;
            }
        }
        if (lat_uses != 1) continue;
        const aff = analyzeAffine(&ctx, expr, 0) orelse continue;
        acc_phi[nacc] = acc;
        acc_init[nacc] = pre_v;
        acc_next[nacc] = lat_v;
        acc_next_blk[nacc] = @intCast(nb);
        acc_is_sub[nacc] = is_sub;
        acc_aff[nacc] = aff;
        acc_phi_idx[nacc] = @intCast(ii);
        nacc += 1;
    }
    if (nacc == 0) return false;

    // Build the closed form into a buffer.
    var em = ScevEmit{ .f = f };
    if (!em.ok(40 + nacc * 12)) return false;
    const c0 = em.konst(0);
    const c1 = em.konst(1);
    // N = max(0, limit - ivinit [+1])
    var nraw = em.bin(.sub, limit, ivinit);
    if (cmp_le) nraw = em.bin(.add, nraw, c1);
    const cmpn = em.bin(.cmp_lt, nraw, c0);
    const nvN = em.sel(cmpn, c0, nraw);
    // tri = N(N-1)/2 = (N>>1)(N-1) + (N&1)((N-1)>>1)
    const nm1 = em.bin(.sub, nvN, c1);
    const h1 = em.bin(.ushr, nvN, c1);
    const t2 = em.bin(.mul, h1, nm1);
    const odd = em.bin(.bit_and, nvN, c1);
    const h2 = em.bin(.ushr, nm1, c1);
    const t5 = em.bin(.mul, odd, h2);
    const tri = em.bin(.add, t2, t5);
    // base = N*ivinit + tri  (ivinit == 0 -> base = tri)
    var base = tri;
    if (!(const_known[ivinit] and const_val[ivinit] == 0)) {
        const ni0 = em.bin(.mul, nvN, ivinit);
        base = em.bin(.add, ni0, tri);
    }

    var acc_final: [8]u16 = undefined;
    for (0..nacc) |ai| {
        const aff = acc_aff[ai];
        // aterm = a * base
        var aterm: u16 = 0;
        if (aff.a != 0) {
            if (aff.a == 1) {
                aterm = base;
            } else {
                const ca = em.konst(aff.a);
                aterm = em.bin(.mul, base, ca);
            }
        }
        // Bv = c + sum vc*vv  (loop-invariant), then BN = Bv * N
        var bv: u16 = 0;
        if (aff.c != 0) bv = em.konst(aff.c);
        for (0..aff.nv) |t| {
            if (aff.vc[t] == 0) continue;
            var tv = aff.vv[t];
            if (aff.vc[t] != 1) {
                const cvc = em.konst(aff.vc[t]);
                tv = em.bin(.mul, aff.vv[t], cvc);
            }
            bv = if (bv == 0) tv else em.bin(.add, bv, tv);
        }
        var bn: u16 = 0;
        if (bv != 0) bn = em.bin(.mul, bv, nvN);
        // sum = aterm + bn
        var sum: u16 = 0;
        if (aterm != 0 and bn != 0) {
            sum = em.bin(.add, aterm, bn);
        } else if (aterm != 0) {
            sum = aterm;
        } else if (bn != 0) {
            sum = bn;
        }
        // acc_final = acc_init ± sum
        if (sum == 0) {
            acc_final[ai] = acc_init[ai];
        } else if (acc_is_sub[ai]) {
            acc_final[ai] = em.bin(.sub, acc_init[ai], sum);
        } else {
            acc_final[ai] = em.bin(.add, acc_init[ai], sum);
        }
    }

    // Splice the buffer into the front of the exit block.
    const eb = &f.blocks[exit_b];
    if (eb.inst_count + em.n > MAX_INSTS_PER_BLOCK) return false;
    var s: usize = eb.inst_count;
    while (s > 0) {
        s -= 1;
        eb.insts[s + em.n] = eb.insts[s];
    }
    for (0..em.n) |k| eb.insts[k] = em.buf[k];
    eb.inst_count += @intCast(em.n);

    // Replace uses of each accumulator phi outside the loop with its closed
    // form, then nop the phi and its in-loop update.
    for (0..nacc) |ai| {
        const acc = acc_phi[ai];
        const fin = acc_final[ai];
        for (0..f.block_count) |bj| {
            if ((in_loop & (@as(u128, 1) << @intCast(bj))) != 0) continue;
            for (0..f.blocks[bj].inst_count) |kk| {
                var o = &f.blocks[bj].insts[kk];
                if (o.src1 == acc) o.src1 = fin;
                if (o.src2 == acc) o.src2 = fin;
                for (0..@min(o.arg_count, o.args.len)) |aq| {
                    if (o.args[aq] == acc) o.args[aq] = fin;
                }
            }
        }
        hb.insts[acc_phi_idx[ai]].op = .nop;
        const nblk = &f.blocks[acc_next_blk[ai]];
        for (0..nblk.inst_count) |kk| {
            if (nblk.insts[kk].dest == acc_next[ai]) nblk.insts[kk].op = .nop;
        }
    }
    return true;
}

/// A counted-loop body may also contain integer divisions. They can trap, but
/// do not mutate observable state; cloning each iteration in source order keeps
/// the first trap (if any) at the same point. Calls and memory accesses remain
/// excluded so unrolling cannot reorder external effects.
fn isUnrollableCountedBodyOp(op: IROp) bool {
    return isPureHeaderOp(op) or switch (op) {
        .div, .mod, .udiv, .umod => true,
        else => false,
    };
}

/// Maximum repetitions the counted-loop unroller should emit for one loop.
///
/// `@unroll(N)` on the function overrides the size heuristic:
///   * N == 1       -> 0: keep this loop rolled.
///   * 2 <= N <= 8  -> N, provided the vreg budget can hold the copies;
///                     otherwise fall back to the heuristic below.
/// The heuristic unrolls 8x for tiny bodies and 4x for larger ones (the
/// division-heavy bodies this pass accepts are capped separately), and never
/// when even 4 copies would not fit the vreg budget.
pub fn unrollFactorFor(f: *const IRFn, body_len: u16) u16 {
    const fits = struct {
        fn check(vregs: u16, blen: u16, factor: u16) bool {
            // Widen before adding: vregs can exceed MAX_TRACKED_VREGS in a
            // malformed IRFn and the subtraction would underflow.
            const need: u32 = @as(u32, blen) * factor + 32;
            return @as(u32, vregs) + need < MAX_TRACKED_VREGS;
        }
    }.check;
    const hint = f.accel.unroll_factor;
    if (hint == 1) return 0;
    if (hint >= 2 and hint <= 8) {
        const h: u16 = @intCast(hint);
        if (fits(f.vreg_count, body_len, h)) return h;
    }
    if (body_len <= 6 and fits(f.vreg_count, body_len, 8)) return 8;
    if (fits(f.vreg_count, body_len, 4)) return 4;
    return 0;
}

fn unrollCountedLoops(f: *IRFn) bool {
    if (f.block_count < 2 or f.block_count + 4 > MAX_BLOCKS_PER_FN) return false;
    if (f.vreg_count + 128 >= MAX_TRACKED_VREGS) return false;

    var def_cnt: [MAX_TRACKED_VREGS]u16 = undefined;
    isSingleDefVregTable(f, &def_cnt);
    var const_known: [MAX_TRACKED_VREGS]bool = @splat(false);
    var const_val: [MAX_TRACKED_VREGS]i64 = @splat(0);
    for (0..f.block_count) |bi| {
        for (0..f.blocks[bi].inst_count) |ii| {
            const inst = f.blocks[bi].insts[ii];
            if (inst.op == .const_int and inst.dest > 0 and inst.dest < MAX_TRACKED_VREGS and def_cnt[inst.dest] == 1) {
                const_known[inst.dest] = true;
                const_val[inst.dest] = inst.imm;
            }
        }
    }

    var in_deg: [MAX_BLOCKS_PER_FN]u16 = @splat(0);
    for (0..f.block_count) |bi| {
        const b = &f.blocks[bi];
        if (b.inst_count == 0) continue;
        const term = b.insts[b.inst_count - 1];
        if (term.op == .jump and term.target_block < f.block_count) {
            in_deg[term.target_block] += 1;
        } else if (term.op == .cond_jump) {
            if (term.target_block < f.block_count) in_deg[term.target_block] += 1;
            if (term.alt_block < f.block_count) in_deg[term.alt_block] += 1;
        }
    }

    var changed = false;
    const orig_bc = f.block_count;
    var bi_u: usize = 1;
    while (bi_u < orig_bc) : (bi_u += 1) {
        if (f.block_count + 4 > MAX_BLOCKS_PER_FN or f.vreg_count + 96 >= MAX_TRACKED_VREGS) break;
        const bi: u16 = @intCast(bi_u);
        const b = &f.blocks[bi];
        if (b.inst_count < 3 or b.inst_count > 14) continue;
        if (in_deg[bi] != 2) continue;

        const term = b.insts[b.inst_count - 1];
        if (term.op != .cond_jump or term.target_block != bi or term.alt_block == bi) continue;
        const exit_bi = term.alt_block;
        if (exit_bi >= f.block_count) continue;

        const cmp_inst = b.insts[b.inst_count - 2];
        if ((cmp_inst.op != .cmp_lt and cmp_inst.op != .cmp_le) or cmp_inst.dest == 0 or cmp_inst.dest != term.src1) continue;
        const cmp_op = cmp_inst.op;
        const iv = cmp_inst.src1;
        const limit = cmp_inst.src2;
        if (iv == 0 or limit == 0 or iv == limit) continue;

        // Verify pure loop body and count writes to `iv` and `limit`
        var body_pure = true;
        var iv_defs: u16 = 0;
        var iv_def_idx: u16 = 0;
        var limit_defs: u16 = 0;
        var division_ops: u8 = 0;
        const body_len: u16 = b.inst_count - 2;
        for (0..body_len) |ii| {
            const inst = b.insts[ii];
            if (!isUnrollableCountedBodyOp(inst.op)) {
                body_pure = false;
                break;
            }
            if (inst.op == .div or inst.op == .mod or inst.op == .udiv or inst.op == .umod) {
                division_ops += 1;
                // Constant-division code is substantially larger than the
                // other scalar ops this loop unroller targets. Keep the useful
                // recurrence case (one divide per iteration) but reject heavy
                // bodies such as matrix loops with multiple remainders; unrolling
                // those duplicates too much code and regresses them.
                if (division_ops > 1) {
                    body_pure = false;
                    break;
                }
            }
            if (inst.dest == limit) limit_defs += 1;
            if (inst.dest == iv) {
                iv_defs += 1;
                iv_def_idx = @intCast(ii);
            }
        }
        if (!body_pure or limit_defs != 0 or iv_defs != 1) continue;

        // Verify `iv` is incremented by constant +1 and not read inside body after update.
        // After SSA destruction the loop-carried slot is often updated as
        // `tmp = iv + 1; iv = copy tmp`, rather than defining `iv` directly.
        // Recognize that exact single-def copy form too; otherwise ordinary
        // counted while loops miss unrolling after mem2reg/destructSSA.
        const iv_inst = b.insts[iv_def_idx];
        var step_inst: ?IRInst = null;
        if (iv_inst.op == .add) {
            step_inst = iv_inst;
        } else if (iv_inst.op == .copy and iv_inst.src1 > 0 and iv_inst.src1 < MAX_TRACKED_VREGS and def_cnt[iv_inst.src1] == 1) {
            for (0..iv_def_idx) |ii| {
                const candidate = b.insts[ii];
                if (candidate.dest == iv_inst.src1 and candidate.op == .add) {
                    step_inst = candidate;
                    break;
                }
            }
        }
        var step_ok = false;
        var const_one: u16 = 0;
        if (step_inst) |update| {
            if (update.src1 == iv and update.src2 < MAX_TRACKED_VREGS and const_known[update.src2] and const_val[update.src2] == 1) {
                step_ok = true;
                const_one = update.src2;
            } else if (update.src2 == iv and update.src1 < MAX_TRACKED_VREGS and const_known[update.src1] and const_val[update.src1] == 1) {
                step_ok = true;
                const_one = update.src1;
            }
        }
        if (!step_ok) continue;

        var read_after_iv = false;
        for (iv_def_idx + 1..body_len) |ii| {
            if (instReadsVreg(b.insts[ii], iv)) {
                read_after_iv = true;
                break;
            }
        }
        if (read_after_iv) continue;

        // Find the unique outside predecessor entering `bi`
        var pre_bi: u16 = 0xFFFF;
        for (0..orig_bc) |pi| {
            if (pi == bi) continue;
            const pb = &f.blocks[pi];
            if (pb.inst_count == 0) continue;
            const pt = pb.insts[pb.inst_count - 1];
            if ((pt.op == .jump and pt.target_block == bi) or
                (pt.op == .cond_jump and (pt.target_block == bi or pt.alt_block == bi)))
            {
                if (pre_bi != 0xFFFF) {
                    pre_bi = 0xFFFE;
                    break;
                }
                pre_bi = @intCast(pi);
            }
        }
        if (pre_bi >= orig_bc) continue;

        // Repetition count: @unroll(N) on the function overrides the heuristic
        // (and @unroll(1) opts this loop out entirely).
        const unroll_factor = unrollFactorFor(f, body_len);
        if (unroll_factor == 0) continue;

        // Allocate 4 blocks: b_chk_min, b_chk_4x, b_4x, b_tail_hdr
        const b_chk_min: u16 = f.block_count;
        const b_chk_4x: u16 = f.block_count + 1;
        const b_4x: u16 = f.block_count + 2;
        const b_tail_hdr: u16 = f.block_count + 3;
        f.block_count += 4;

        // Redirect outside predecessor -> b_chk_min
        var pt = &f.blocks[pre_bi].insts[f.blocks[pre_bi].inst_count - 1];
        if (pt.op == .jump) {
            pt.target_block = b_chk_min;
        } else if (pt.op == .cond_jump) {
            if (pt.target_block == bi) pt.target_block = b_chk_min;
            if (pt.alt_block == bi) pt.alt_block = b_chk_min;
        }

        const c_min_v = f.vreg_count;
        const ok_min_v = f.vreg_count + 1;
        const c3_v = f.vreg_count + 2;
        const limit_m3_v = f.vreg_count + 3;
        const ok4_v = f.vreg_count + 4;
        const cmp4_v = f.vreg_count + 5;
        const cmpt_v = f.vreg_count + 6;
        const uf_v = f.vreg_count + 7;
        f.vreg_count += 8;

        const unroll_m: i64 = @as(i64, unroll_factor) - 1;

        f.blocks[b_chk_min].inst_count = 3;
        f.blocks[b_chk_min].insts[0] = .{ .op = .const_int, .dest = c_min_v, .imm = -9000000000000000000 };
        f.blocks[b_chk_min].insts[1] = .{ .op = .cmp_ge, .dest = ok_min_v, .src1 = limit, .src2 = c_min_v };
        f.blocks[b_chk_min].insts[2] = .{ .op = .cond_jump, .src1 = ok_min_v, .target_block = b_chk_4x, .alt_block = b_tail_hdr };

        f.blocks[b_chk_4x].inst_count = 5;
        f.blocks[b_chk_4x].insts[0] = .{ .op = .const_int, .dest = c3_v, .imm = unroll_m };
        f.blocks[b_chk_4x].insts[1] = .{ .op = .const_int, .dest = uf_v, .imm = unroll_factor };
        f.blocks[b_chk_4x].insts[2] = .{ .op = .sub, .dest = limit_m3_v, .src1 = limit, .src2 = c3_v };
        f.blocks[b_chk_4x].insts[3] = .{ .op = cmp_op, .dest = ok4_v, .src1 = iv, .src2 = limit_m3_v };
        f.blocks[b_chk_4x].insts[4] = .{ .op = .cond_jump, .src1 = ok4_v, .target_block = b_4x, .alt_block = b_tail_hdr };

        // Identify loop-local single-def temps (defined & only read within this body after definition)
        var blk_def_cnt: [MAX_TRACKED_VREGS]u16 = @splat(0);
        for (0..body_len) |ii| {
            const d = b.insts[ii].dest;
            if (d > 0 and d < MAX_TRACKED_VREGS) blk_def_cnt[d] += 1;
        }
        var total_uses: [MAX_TRACKED_VREGS]u16 = @splat(0);
        for (0..orig_bc) |obi| {
            for (0..f.blocks[obi].inst_count) |oii| {
                const oi = f.blocks[obi].insts[oii];
                if (oi.src1 > 0 and oi.src1 < MAX_TRACKED_VREGS) total_uses[oi.src1] +|= 1;
                if (oi.src2 > 0 and oi.src2 < MAX_TRACKED_VREGS) total_uses[oi.src2] +|= 1;
                for (0..@min(oi.arg_count, oi.args.len)) |ai| {
                    const a = oi.args[ai];
                    if (a > 0 and a < MAX_TRACKED_VREGS) total_uses[a] +|= 1;
                }
            }
        }
        var body_uses: [MAX_TRACKED_VREGS]u16 = @splat(0);
        for (0..body_len) |ii| {
            const bi_inst = b.insts[ii];
            if (bi_inst.src1 > 0 and bi_inst.src1 < MAX_TRACKED_VREGS) body_uses[bi_inst.src1] +|= 1;
            if (bi_inst.src2 > 0 and bi_inst.src2 < MAX_TRACKED_VREGS) body_uses[bi_inst.src2] +|= 1;
        }
        var is_defined_in_body: [MAX_TRACKED_VREGS]bool = @splat(false);
        var is_loop_carried: [MAX_TRACKED_VREGS]bool = @splat(false);
        is_loop_carried[iv] = true;
        var iv_read_in_body = false;
        for (0..body_len) |ii| {
            const bi_inst = b.insts[ii];
            if (!(bi_inst.dest == iv and bi_inst.op == .add) and instReadsVreg(bi_inst, iv)) {
                iv_read_in_body = true;
            }
            const s1 = bi_inst.src1;
            if (s1 > 0 and s1 < MAX_TRACKED_VREGS and !is_defined_in_body[s1]) is_loop_carried[s1] = true;
            const s2 = bi_inst.src2;
            if (s2 > 0 and s2 < MAX_TRACKED_VREGS and !is_defined_in_body[s2]) is_loop_carried[s2] = true;
            for (0..@min(bi_inst.arg_count, bi_inst.args.len)) |ai| {
                const a = bi_inst.args[ai];
                if (a > 0 and a < MAX_TRACKED_VREGS and !is_defined_in_body[a]) is_loop_carried[a] = true;
            }
            if (bi_inst.dest > 0 and bi_inst.dest < MAX_TRACKED_VREGS) {
                is_defined_in_body[bi_inst.dest] = true;
            }
        }

        var cur_map: [MAX_TRACKED_VREGS]u16 = undefined;
        for (0..MAX_TRACKED_VREGS) |k| cur_map[k] = @intCast(k);
        var iv_mul_dest: [MAX_INSTS_PER_BLOCK]u16 = @splat(0);
        var iv_mul_const: [MAX_INSTS_PER_BLOCK]u16 = @splat(0);
        var iv_mul_fed: [MAX_INSTS_PER_BLOCK]bool = @splat(false);
        var iv_add_for_mul: [MAX_INSTS_PER_BLOCK]u16 = @splat(0);
        var iv_add_dest: [MAX_INSTS_PER_BLOCK]u16 = @splat(0);
        var iv_add_inv: [MAX_INSTS_PER_BLOCK]bool = @splat(false);
        var iv_add_inv_dest: [MAX_INSTS_PER_BLOCK]u16 = @splat(0);

        for (0..body_len) |ii| {
            const bi_inst = b.insts[ii];
            if (bi_inst.op == .mul) {
                var c_side: u16 = 0;
                if (bi_inst.src1 == iv and bi_inst.src2 > 0 and bi_inst.src2 < MAX_TRACKED_VREGS and const_known[bi_inst.src2]) {
                    c_side = bi_inst.src2;
                } else if (bi_inst.src2 == iv and bi_inst.src1 > 0 and bi_inst.src1 < MAX_TRACKED_VREGS and const_known[bi_inst.src1]) {
                    c_side = bi_inst.src1;
                }
                if (c_side != 0) {
                    iv_mul_const[ii] = c_side;
                    for (ii + 1..body_len) |chk_add| {
                        const ai = b.insts[chk_add];
                        if (ai.op == .add) {
                            if (ai.src1 == bi_inst.dest) {
                                if (ai.src2 > 0 and ai.src2 < MAX_TRACKED_VREGS and blk_def_cnt[ai.src2] == 0) {
                                    iv_mul_fed[ii] = true;
                                    iv_add_for_mul[chk_add] = @intCast(ii + 1);
                                    break;
                                }
                            } else if (ai.src2 == bi_inst.dest) {
                                if (ai.src1 > 0 and ai.src1 < MAX_TRACKED_VREGS and blk_def_cnt[ai.src1] == 0) {
                                    iv_mul_fed[ii] = true;
                                    iv_add_for_mul[chk_add] = @intCast(ii + 1);
                                    break;
                                }
                            }
                        }
                    }
                }
            } else if (bi_inst.op == .add and bi_inst.dest != iv) {
                if (bi_inst.src1 == iv and bi_inst.src2 > 0 and bi_inst.src2 < MAX_TRACKED_VREGS and blk_def_cnt[bi_inst.src2] == 0) {
                    iv_add_inv[ii] = true;
                } else if (bi_inst.src2 == iv and bi_inst.src1 > 0 and bi_inst.src1 < MAX_TRACKED_VREGS and blk_def_cnt[bi_inst.src1] == 0) {
                    iv_add_inv[ii] = true;
                }
            }
        }

        var all_iv_reads_handled = true;
        for (0..body_len) |ii| {
            const bi_inst = b.insts[ii];
            if (bi_inst.dest == iv and bi_inst.op == .add) continue;
            if (instReadsVreg(bi_inst, iv)) {
                if (iv_mul_const[ii] != 0 and iv_mul_fed[ii]) {
                    // handled by iv_add_for_mul in subsequent reps
                } else if (iv_add_inv[ii]) {
                    // handled by iv_add_inv in subsequent reps
                } else {
                    all_iv_reads_handled = false;
                }
            }
        }

        var iv_rep_vregs: [8]u16 = @splat(0);
        iv_rep_vregs[0] = iv;
        var iv_rep_k_vregs: [8]u16 = @splat(0);
        if (iv_read_in_body and !all_iv_reads_handled) {
            var r: usize = 1;
            while (r < unroll_factor) : (r += 1) {
                if (f.vreg_count + 2 < MAX_TRACKED_VREGS) {
                    const k_v = f.vreg_count;
                    f.vreg_count += 1;
                    const r_iv = f.vreg_count;
                    f.vreg_count += 1;
                    iv_rep_k_vregs[r] = k_v;
                    iv_rep_vregs[r] = r_iv;
                }
            }
            all_iv_reads_handled = true;
        }

        var w4: u16 = 0;
        var rep: usize = 0;
        while (rep < unroll_factor) : (rep += 1) {
            if (rep > 0 and iv_rep_vregs[rep] != 0 and w4 + 2 < MAX_INSTS_PER_BLOCK - 32) {
                const r_iv = iv_rep_vregs[rep];
                const k_v = iv_rep_k_vregs[rep];
                f.blocks[b_4x].insts[w4] = .{ .op = .const_int, .dest = k_v, .imm = @intCast(rep) };
                w4 += 1;
                f.blocks[b_4x].insts[w4] = .{ .op = .add, .dest = r_iv, .src1 = iv, .src2 = k_v };
                w4 += 1;
                cur_map[iv] = r_iv;
            } else if (rep == 0) {
                cur_map[iv] = iv;
            }
            for (0..body_len) |ii| {
                var ni = b.insts[ii];
                if (ni.src1 > 0 and ni.src1 < MAX_TRACKED_VREGS) ni.src1 = cur_map[ni.src1];
                if (ni.src2 > 0 and ni.src2 < MAX_TRACKED_VREGS) ni.src2 = cur_map[ni.src2];
                for (0..@min(ni.arg_count, ni.args.len)) |ai| {
                    if (ni.args[ai] > 0 and ni.args[ai] < MAX_TRACKED_VREGS) ni.args[ai] = cur_map[ni.args[ai]];
                }

                if ((!iv_read_in_body or all_iv_reads_handled) and ni.dest == iv and ni.op == .add) {
                    continue;
                }
                // A variable updated in place (`x = add x, k`) reads the value
                // produced by the previous repetition, not the original vreg:
                // the rename above only rewrites reads of the variable's original
                // index. Record the new definition so later repetitions chain
                // instead of all reading the first repetition's result (which
                // advanced the loop by one step per unrolled block).
                const reads_own_dest = ni.dest > 0 and ni.dest < MAX_TRACKED_VREGS and
                    instReadsVreg(ni, ni.dest);

                if (rep > 0 and iv_mul_const[ii] != 0 and iv_mul_fed[ii]) {
                    continue;
                }

                if (ni.dest > 0 and ni.dest < MAX_TRACKED_VREGS) {
                    if (ni.op == .copy and ni.src1 > 0 and ni.src1 < MAX_TRACKED_VREGS) {
                        cur_map[ni.dest] = ni.src1;
                        continue;
                    }
                    if (f.vreg_count < MAX_TRACKED_VREGS) {
                        const fv = f.vreg_count;
                        f.vreg_count += 1;
                        cur_map[ni.dest] = fv;
                        ni.dest = fv;
                        // Fresh definitions are what later repetitions (and the
                        // write-back) read; without this entry the chain keeps
                        // reading the first repetition's vreg.
                        cur_map[fv] = fv;
                    }
                }

                if (iv_mul_const[ii] != 0) {
                    if (rep == 0) {
                        iv_mul_dest[ii] = ni.dest;
                    } else if (iv_mul_dest[ii] != 0) {
                        ni.op = .add;
                        ni.src1 = iv_mul_dest[ii];
                        ni.src2 = iv_mul_const[ii];
                        iv_mul_dest[ii] = ni.dest;
                    }
                } else if (iv_add_for_mul[ii] != 0) {
                    const orig_mul: usize = @as(usize, iv_add_for_mul[ii]) - 1;
                    if (rep == 0) {
                        iv_add_dest[ii] = ni.dest;
                    } else if (iv_add_dest[ii] != 0) {
                        ni.op = .add;
                        ni.src1 = iv_add_dest[ii];
                        ni.src2 = iv_mul_const[orig_mul];
                        iv_add_dest[ii] = ni.dest;
                    }
                } else if (iv_add_inv[ii]) {
                    if (rep == 0) {
                        iv_add_inv_dest[ii] = ni.dest;
                    } else if (const_one != 0 and iv_add_inv_dest[ii] != 0) {
                        ni.op = .add;
                        ni.src1 = iv_add_inv_dest[ii];
                        ni.src2 = const_one;
                        iv_add_inv_dest[ii] = ni.dest;
                    }
                }

                if (reads_own_dest) {
                    // re-point the read at the fresh definition
                    if (ni.src1 == ni.dest) ni.src1 = ni.dest;
                    cur_map[ni.dest] = ni.dest;
                }
                if (w4 < MAX_INSTS_PER_BLOCK - 32) {
                    f.blocks[b_4x].insts[w4] = ni;
                    w4 += 1;
                }
            }
        }

        // Emit write-backs for loop-carried variables that were updated in the unrolled repetitions
        if ((!iv_read_in_body or all_iv_reads_handled) and w4 < MAX_INSTS_PER_BLOCK - 2) {
            f.blocks[b_4x].insts[w4] = .{ .op = .add, .dest = iv, .src1 = iv, .src2 = uf_v };
            w4 += 1;
        }

        // One write-back per loop-carried variable: cur_map holds that variable's
        // last definition in the unrolled body, and its home vreg has to receive
        // that value before the loop arcs back. The write-backs are a *simultaneous*
        // assignment, not a sequence - every one of them must read the value its
        // source vreg held at the end of the body, before any write-back overwrites
        // it. Emitting them in vreg-index order (what this loop used to do) is wrong
        // the moment one variable's source is another variable's destination: an
        // `a = b; b = t` swap, or a longer rotation `t = a; a = b; b = t`, has the
        // earlier copy clobber the very vreg the later one still has to read, so a
        // variable lands on a stale value at the loop exit. This is the in-place
        // update renaming the coalescer's `def_cnt[dst] != 1` guard refuses to hand
        // us; scheduling the write-backs as a parallel copy is what makes it safe.
        //
        // Emit a write-back only once no remaining write-back reads its destination
        // (then writing it cannot clobber a value still owed). When every remaining
        // write-back is blocked that way they form a cycle - park one cycle source in
        // a fresh temporary, which turns the cycle into a chain, and resume.
        var wb_dest: [64]u16 = undefined;
        var wb_src: [64]u16 = undefined;
        var wb_done: [64]bool = undefined;
        var wb_n: usize = 0;
        for (0..MAX_TRACKED_VREGS) |orig_v| {
            if (orig_v == iv) continue;
            if (!is_loop_carried[orig_v]) continue;
            if (cur_map[orig_v] == orig_v) continue;
            if (wb_n >= wb_dest.len) break;
            wb_dest[wb_n] = @intCast(orig_v);
            wb_src[wb_n] = cur_map[orig_v];
            wb_done[wb_n] = false;
            wb_n += 1;
        }
        var wb_progress = wb_n > 0;
        while (wb_progress) {
            wb_progress = false;
            var wi: usize = 0;
            while (wi < wb_n) : (wi += 1) {
                if (wb_done[wi]) continue;
                var read_by_other = false;
                var wj: usize = 0;
                while (wj < wb_n) : (wj += 1) {
                    if (wj == wi or wb_done[wj]) continue;
                    if (wb_src[wj] == wb_dest[wi]) {
                        read_by_other = true;
                        break;
                    }
                }
                if (read_by_other) continue;
                if (w4 < MAX_INSTS_PER_BLOCK - 2) {
                    f.blocks[b_4x].insts[w4] = .{ .op = .copy, .dest = wb_dest[wi], .src1 = wb_src[wi] };
                    w4 += 1;
                }
                wb_done[wi] = true;
                wb_progress = true;
            }
            if (wb_progress) continue;
            // Remaining write-backs are on a cycle: save one source to a fresh temp.
            for (0..wb_n) |wk| {
                if (wb_done[wk]) continue;
                if (f.vreg_count + 1 < MAX_TRACKED_VREGS and w4 < MAX_INSTS_PER_BLOCK - 2) {
                    const t_v: u16 = @intCast(f.vreg_count);
                    f.vreg_count += 1;
                    f.blocks[b_4x].insts[w4] = .{ .op = .copy, .dest = t_v, .src1 = wb_src[wk] };
                    w4 += 1;
                    wb_src[wk] = t_v;
                    wb_progress = true;
                }
                break;
            }
        }

        f.blocks[b_4x].insts[w4] = .{ .op = cmp_op, .dest = cmp4_v, .src1 = iv, .src2 = limit_m3_v };
        f.blocks[b_4x].insts[w4 + 1] = .{ .op = .cond_jump, .src1 = cmp4_v, .target_block = b_4x, .alt_block = b_tail_hdr };
        f.blocks[b_4x].inst_count = w4 + 2;

        f.blocks[b_tail_hdr].inst_count = 2;
        f.blocks[b_tail_hdr].insts[0] = .{ .op = cmp_op, .dest = cmpt_v, .src1 = iv, .src2 = limit };
        f.blocks[b_tail_hdr].insts[1] = .{ .op = .cond_jump, .src1 = cmpt_v, .target_block = bi, .alt_block = exit_bi };

        changed = true;
    }
    return changed;
}

// ════════════════════════════════════════════════════════════════════════════
// REDUNDANT ACCESS CHECKS — one check per address, not one per access
//
// `sum[best] += v` lowers to two independent heap accesses, a `@read_u64` and a
// `@write_u64`, each with its own `@ptr_add` and its own chunk-precise bounds
// check. In the emitted code the pair costs 13 instructions where the
// arithmetic needs three:
//
//     lea  (%r13,%rsi,8),%rax        lea  (%r13,%rsi,8),%rax
//     cmp  [chunk_lo],%rax           cmp  [chunk_lo],%rax
//     jb   cold                      jb   cold
//     cmp  [chunk_hi],%rax           cmp  [chunk_hi],%rax
//     ja   cold                      ja   cold
//     mov  (%rax),%r8                mov  %r8,(%rax)
//     add  %r10,%r8
//
// The second check is a tautology. It tests the same pointer against the same
// single-entry inline chunk cache ([DATA_VADDR+0xC0..0xC8]), and between the
// two accesses nothing ran that can move that cache: only the allocator, the
// free ring and the chunk verifier write it, all of them calls, and every
// pointer a check lets through lies inside a heap chunk while the cache lives
// in the runtime data page. So on every path that reaches the second access,
// the second check passes.
//
// This pass therefore marks it `unchecked_access` — the same flag span hoisting
// uses — which drops the probe `lea` and the four check instructions and lets
// the access fold back into its SIB operand (`mov %r8,(%r13,%rsi,8)`).
//
// SAFETY. This removes *redundant* checks, never a needed one. An access is
// only unchecked when the same basic block already checked the identical
// address a few instructions earlier and that check still traps: a program that
// would fault keeps faulting, at the first access instead of the second. The
// identity is structural, not name-based — two accesses match only when both
// addresses are `@ptr_add(b, i)` or `b + i` over the same unredefined vregs, or
// when both read the same unredefined vreg directly.
// Anything that can branch, call, allocate or write memory drops every anchor,
// so the window this pass looks through is a straight-line run of arithmetic.
// A store clears the anchors even though a verified store cannot reach the
// cache: keeping them would need that argument to hold for every future access
// op, and it buys nothing on the read-modify-write shape this pass exists for.
const AccessCheckKind = struct { size: u8, is_store: bool };

/// Heap access ops whose native lowering performs a bounds check and whose C
/// lowering honours `unchecked_access`. Direct 64-bit dereferences share the
/// same check semantics as the u64 builtins; field accesses stay out because
/// their offset is folded into the check at a different point in codegen.
fn accessCheckKind(op: IROp) ?AccessCheckKind {
    return switch (op) {
        .call_read_byte => .{ .size = 1, .is_store = false },
        .call_write_byte => .{ .size = 1, .is_store = true },
        .call_read_u32 => .{ .size = 4, .is_store = false },
        .call_write_u32 => .{ .size = 4, .is_store = true },
        .call_read_u64, .deref_load => .{ .size = 8, .is_store = false },
        .call_write_u64, .deref_store => .{ .size = 8, .is_store = true },
        // The inline index guard: `check_ptr addr, width`. Treating it as an
        // access lets the dedup pass see it, but it is a *bigger* claim than a
        // single load - it says `width` bytes are in one chunk - so it only ever
        // covers accesses no wider than itself (`checkSizeImplies` already
        // refuses a 1-byte check covering anything).
        .check_ptr => .{ .size = 8, .is_store = false },
        else => null,
    };
}

fn accessCheckAddress(inst: *const IRInst) u16 {
    return switch (inst.op) {
        .deref_load, .deref_store => inst.src1,
        else => if (inst.arg_count > 0) inst.args[0] else 0,
    };
}

/// Does a passed check of `early_size` imply the same pointer would pass a
/// check of `late_size`? The deferred form of `emitPtrTrapN` compares
/// `[lo] <= p <= [hi]` for every size, but its inline fallback accepts
/// `p == hi` only for multi-byte accesses, so a 1-byte check is the stricter
/// of the two and cannot be implied by a wider one.
fn checkSizeImplies(early_size: u8, late_size: u8) bool {
    if (late_size != 1) return true;
    return early_size == 1;
}

/// Ops that cannot branch, call, allocate, free, touch memory or the chunk
/// cache, so an anchor established before them is still valid after them.
/// `@ptr_add` and ordinary `add` are transparent too; when they form an address
/// they are handled separately below so the resulting identity can be reused.
fn isCheckTransparentOp(op: IROp) bool {
    return switch (op) {
        .const_int,
        .const_str,
        // Bounds guards and `check_ptr` may trap but do not mutate the accessed
        // memory, so a prior same-block proof remains valid after them.
        .bounds_check,
        .check_ptr,
        .copy,
        .load_local,
        .call_ptr_add,
        .add,
        .sub,
        .mul,
        .div,
        .udiv,
        .mod,
        .umod,
        .shl,
        .shr,
        .ushr,
        .bit_and,
        .bit_or,
        .bit_xor,
        .bit_not,
        .logic_not,
        .neg,
        .select,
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
        .sext8,
        .sext16,
        .sext32,
        .zext8,
        .zext16,
        .zext32,
        .fadd,
        .fsub,
        .fmul,
        .fdiv,
        .fneg,
        => true,
        else => false,
    };
}

fn dedupAccessChecksFn(f: *IRFn) bool {
    const MAX_IDS: usize = 32;
    const MAX_ANCHORS: usize = 8;

    // Address identities currently known: `id_addr` holds `@ptr_add(base, idx)`
    // with neither operand redefined since.
    var id_addr: [MAX_IDS]u16 = undefined;
    var id_base: [MAX_IDS]u16 = undefined;
    var id_idx: [MAX_IDS]u16 = undefined;
    var id_n: usize = 0;

    // Addresses this block has already paid a check for.
    var an_base: [MAX_ANCHORS]u16 = undefined;
    var an_idx: [MAX_ANCHORS]u16 = undefined;
    var an_plain: [MAX_ANCHORS]u16 = undefined;
    var an_size: [MAX_ANCHORS]u8 = undefined;
    var an_n: usize = 0;

    var changed = false;

    var bi: usize = 0;
    while (bi < f.block_count) : (bi += 1) {
        const b = &f.blocks[bi];
        id_n = 0;
        an_n = 0;

        var ii: usize = 0;
        while (ii < b.inst_count) : (ii += 1) {
            const inst = &b.insts[ii];

            if (accessCheckKind(inst.op)) |ak| {
                const av = accessCheckAddress(inst);
                if (av == 0) {
                    an_n = 0;
                    continue;
                }
                // Resolve before the write below: `dest` may alias `av`.
                var base: u16 = 0;
                var idx: u16 = 0;
                var plain: u16 = av;
                var k: usize = 0;
                while (k < id_n) : (k += 1) {
                    if (id_addr[k] != av) continue;
                    base = id_base[k];
                    idx = id_idx[k];
                    plain = 0;
                    break;
                }

                if (!inst.unchecked_access) {
                    var covered: u8 = 0; // 0 = no, 1 = yes
                    var m: usize = 0;
                    while (m < an_n) : (m += 1) {
                        if (an_plain[m] != plain) continue;
                        if (plain == 0 and (an_base[m] != base or an_idx[m] != idx)) continue;
                        if (!checkSizeImplies(an_size[m], ak.size)) continue;
                        covered = 1;
                        break;
                    }
                    if (covered == 1) {
                        inst.unchecked_access = true;
                        changed = true;
                    } else if (an_n < MAX_ANCHORS) {
                        an_base[an_n] = base;
                        an_idx[an_n] = idx;
                        an_plain[an_n] = plain;
                        an_size[an_n] = ak.size;
                        an_n += 1;
                    }
                }

                // The access defines `dest` (the loaded value, or the void vreg
                // for a store), which retires any identity or anchor naming it.
                const d = inst.dest;
                if (d != 0) {
                    var w: usize = 0;
                    while (w < id_n) {
                        if (id_addr[w] == d or id_base[w] == d or id_idx[w] == d) {
                            id_n -= 1;
                            id_addr[w] = id_addr[id_n];
                            id_base[w] = id_base[id_n];
                            id_idx[w] = id_idx[id_n];
                        } else w += 1;
                    }
                    var u: usize = 0;
                    while (u < an_n) {
                        if (an_plain[u] == d or an_base[u] == d or an_idx[u] == d) {
                            an_n -= 1;
                            an_base[u] = an_base[an_n];
                            an_idx[u] = an_idx[an_n];
                            an_plain[u] = an_plain[an_n];
                            an_size[u] = an_size[an_n];
                        } else u += 1;
                    }
                }
                if (ak.is_store) an_n = 0;
                continue;
            }

            const addr_parts: ?struct { base: u16, idx: u16 } = switch (inst.op) {
                .call_ptr_add => if (inst.arg_count >= 2) .{ .base = inst.args[0], .idx = inst.args[1] } else null,
                // Pointer indexing lowers to an ordinary `add` after scale
                // strength-reduction. The exact operand pair still identifies
                // the same address while neither vreg is redefined.
                .add => .{ .base = inst.src1, .idx = inst.src2 },
                else => null,
            };
            if (addr_parts) |parts| {
                if (inst.dest != 0) {
                    const d = inst.dest;
                    var w: usize = 0;
                    while (w < id_n) {
                        if (id_addr[w] == d or id_base[w] == d or id_idx[w] == d) {
                            id_n -= 1;
                            id_addr[w] = id_addr[id_n];
                            id_base[w] = id_base[id_n];
                            id_idx[w] = id_idx[id_n];
                        } else w += 1;
                    }
                    var u: usize = 0;
                    while (u < an_n) {
                        if (an_plain[u] == d or an_base[u] == d or an_idx[u] == d) {
                            an_n -= 1;
                            an_base[u] = an_base[an_n];
                            an_idx[u] = an_idx[an_n];
                            an_plain[u] = an_plain[an_n];
                            an_size[u] = an_size[an_n];
                        } else u += 1;
                    }
                    // An in-place add overwrites one of its inputs, so that
                    // old operand value no longer has a vreg identity we can
                    // safely use to recognize a later address expression.
                    if (parts.base != 0 and parts.base != d and parts.idx != d and id_n < MAX_IDS) {
                        id_addr[id_n] = d;
                        id_base[id_n] = parts.base;
                        id_idx[id_n] = parts.idx;
                        id_n += 1;
                    }
                }
                continue;
            }

            if (!isCheckTransparentOp(inst.op)) {
                // A call, a store, a guard, a terminator or anything else whose
                // effects this pass does not model: every anchor dies.
                an_n = 0;
                id_n = 0;
                continue;
            }

            // Transparent, but it still redefines `dest`.
            const d = inst.dest;
            if (d != 0) {
                var w: usize = 0;
                while (w < id_n) {
                    if (id_addr[w] == d or id_base[w] == d or id_idx[w] == d) {
                        id_n -= 1;
                        id_addr[w] = id_addr[id_n];
                        id_base[w] = id_base[id_n];
                        id_idx[w] = id_idx[id_n];
                    } else w += 1;
                }
                var u: usize = 0;
                while (u < an_n) {
                    if (an_plain[u] == d or an_base[u] == d or an_idx[u] == d) {
                        an_n -= 1;
                        an_base[u] = an_base[an_n];
                        an_idx[u] = an_idx[an_n];
                        an_plain[u] = an_plain[an_n];
                        an_size[u] = an_size[an_n];
                    } else u += 1;
                }
            }
        }
    }
    return changed;
}

// ════════════════════════════════════════════════════════════════════════════
// SPAN COALESCING - one check for a run of adjacent accesses
// ════════════════════════════════════════════════════════════════════════════
// A loop written for independent accumulator chains - `a0 += x * w[o]`,
// `a1 += x * w[o + 1]`, ... - touches `w[o]`, `w[o+1]`, `w[o+2]`, `w[o+3]` in
// one iteration. In C that is free: the compiler sees scalar loads from one
// object and hoists a single bounds argument. Here every `*p` carries its own
// inline verifier (`lir_chk_ptr_n`), so the four columns pay four probes plus
// four address computations, and four columns measured *slower* than two while
// the same code in C gained 3.2x. This pass buys the C behaviour back: a run of
// accesses that is contiguous in memory is verified once, on the lowest
// address, and the members become `unchecked_access`.
//
//     guard w+o, 32            <- inserted at the first access
//     x0 = *w+o                <- unchecked now
//     x1 = *(w+o+8)            <- unchecked now
//     x2 = *(w+o+16)
//     x3 = *(w+o+24)
//
// Sound: `check_ptr p, n` accepts exactly the addresses whose `n` bytes lie
// inside one live chunk. If `[p, p+n)` is inside the chunk, so is every
// sub-range a member addresses - that is what the span length is for.
//
// Recognised shape, all inside one basic block:
//
//     addr_k = add(ptr, (sym + k*1) * scale)      same ptr, same sym, same scale
//
// i.e. `w[f * D + d + k]` with `f * D + d` the loop-invariant part. The rewrite
// is structural: it matches "the offset grew by exactly one element" and never
// reasons about what `sym` means. Members must be adjacent in instruction order
// with only transparent ops between them, and no call may sit inside the run
// (a free could invalidate the span).
fn spanAccessWidth(inst: *const IRInst) ?u64 {
    return switch (inst.op) {
        .deref_load, .load_mem, .deref_store, .store_mem => 8,
        else => null,
    };
}

const SpanParts = struct {
    ptr: u16, // base vreg, `0` never matches
    sym: u16, // the varying part of the index, before `k`
    scale: u64, // bytes per index unit
    off: i64, // constant index offset, in index units
};

/// The definition of `v` that reaches instruction index `at`.
///
/// Not "the first def". A loop-carried variable is re-defined at the end of the
/// body (`v161 = copy v100`), so a use earlier in the same block is reached by
/// the *other* def - the phi copy in the header block, or an earlier one. Taking
/// the first match made `w[f * D + d + 1]` and `w[f * D + d]` look unrelated,
/// which is exactly the case this pass exists for. When no def precedes `at` the
/// vreg is external to the block and is handled as an opaque term.
fn spanDefBefore(b: *const IRBlock, v: u16, at: usize) ?*const IRInst {
    if (v == 0) return null;
    var i: usize = @min(at, b.inst_count);
    while (i > 0) {
        i -= 1;
        if (b.insts[i].dest == v) return &b.insts[i];
    }
    return null;
}

fn spanDefIn(b: *const IRBlock, v: u16) ?*const IRInst {
    if (v == 0) return null;
    for (b.insts[0..b.inst_count]) |*inst| {
        if (inst.dest == v) return inst;
    }
    return null;
}

/// Constants of one function: a value is a constant when exactly one
/// instruction in the whole function defines it and that instruction is
/// `const_int`.
///
/// The block-local lookup used for addresses is wrong for constants: loop
/// lowering hoists `8`, `D`, `1` and friends into the entry block, so
/// `shl v161, v3` inside the body refers to a `const_int` far away. Without this
/// map every shifted address failed to flatten and the pass found nothing.
const SpanConsts = struct {
    known: [4096]bool = @splat(false),
    val: [4096]i64 = @splat(0),
    multi: [4096]bool = @splat(false),
};

fn spanBuildConsts(f: *IRFn, c: *SpanConsts) void {
    for (f.blocks[0..f.block_count]) |*b| {
        for (b.insts[0..b.inst_count]) |*inst| {
            const d = inst.dest;
            if (d == 0 or d >= c.known.len) continue;
            if (c.known[d] or c.multi[d]) {
                c.known[d] = false;
                c.multi[d] = true;
                continue;
            }
            if (inst.op != .const_int) continue;
            c.known[d] = true;
            c.val[d] = inst.imm;
        }
    }
}

fn spanConstOfAt(c: *const SpanConsts, v: u16, out: *i64) bool {
    if (v == 0 or v >= c.known.len or !c.known[v]) return false;
    out.* = c.val[v];
    return true;
}

fn spanConstOf(b: *const IRBlock, v: u16, out: *i64) bool {
    const d = spanDefIn(b, v) orelse return false;
    if (d.op != .const_int) return false;
    out.* = d.imm;
    return true;
}

/// Parse `(sym + off) * scale` (a `shl` of an `add` by a constant) starting at
/// `v`. `off` may be absent; `scale` may be absent (1 byte per unit).
fn spanIndexExpr(b: *const IRBlock, v: u16, out_scale: *u64, out_sym: *u16, out_off: *i64) bool {
    if (v == 0) return false;
    var scale: u64 = 1;
    var e: u16 = v;
    if (spanDefIn(b, e)) |sd| {
        if (sd.op == .shl) {
            var sh: i64 = 0;
            if (!spanConstOf(b, sd.src2, &sh)) return false;
            if (sh < 0 or sh > 12) return false;
            scale = @as(u64, 1) << @intCast(sh);
            e = sd.src1;
            if (e == 0) return false;
        }
    }
    // Requiring the `add`/`shl` shape is what keeps this from matching a bare
    // pointer: `add(garbage, ptr)` would otherwise look like an index.
    var have_shape = (scale != 1);
    var sym: u16 = e;
    var off: i64 = 0;
    if (spanDefIn(b, e)) |ed| {
        if (ed.op == .add) {
            have_shape = true;
            if (spanConstOf(b, ed.src2, &off)) {
                sym = ed.src1;
            } else if (spanConstOf(b, ed.src1, &off)) {
                sym = ed.src2;
            } else {
                sym = 0;
            }
        }
    }
    if (!have_shape or sym == 0) return false;
    out_scale.* = scale;
    out_sym.* = sym;
    out_off.* = off;
    return true;
}

/// A normalised address: `k + sum(cs[i] * vs[i])`, in BYTES.
///
/// Lowering folds `w[f * D + d + k]` differently for every `k` - one access
/// gets `w + (f*D + d)*8`, the next `w + ((f*D + d) + 1)*8`, the next
/// `w + ((f*D) + (d + 2))*8` - so a structural match on the address tree finds
/// nothing even though the four addresses are 8 bytes apart. Flattening the
/// whole address to a linear form over vregs makes the comparison trivial: two
/// accesses are adjacent exactly when their forms differ by a constant.
const LinForm = struct {
    k: i64 = 0,
    n: u8 = 0,
    vs: [8]u16 = @splat(0),
    cs: [8]i64 = @splat(0),
};

fn spanFormAdd(dst: *LinForm, src: *const LinForm, mul: i64) bool {
    var r = @addWithOverflow(dst.k, src.k *% mul);
    if (r[1] != 0) return false;
    dst.k = r[0];
    for (src.vs[0..src.n], src.cs[0..src.n]) |v, c| {
        var found = false;
        var i: u8 = 0;
        while (i < dst.n) : (i += 1) {
            if (dst.vs[i] != v) continue;
            r = @addWithOverflow(dst.cs[i], c *% mul);
            if (r[1] != 0) return false;
            dst.cs[i] = r[0];
            found = true;
            break;
        }
        if (found) continue;
        if (dst.n >= dst.vs.len) return false;
        dst.vs[dst.n] = v;
        dst.cs[dst.n] = c *% mul;
        dst.n += 1;
    }
    return true;
}

/// Flatten `v` into `dst` scaled by `mul`. Bounded depth so a long chain of
/// adds cannot turn one access into quadratic work.
fn spanFormOfAt(b: *const IRBlock, cs: *const SpanConsts, v: u16, at: usize, dst: *LinForm, mul: i64, depth: u8) bool {
    if (v == 0 or depth > 8) {
        if ((util.getEnv("LIR_OPTDBG_SPANX") != null)) std.debug.print("F v={d} d={d}\n", .{ v, depth });
        return false;
    }
    const d = spanDefBefore(b, v, at) orelse {
        // A constant hoisted into the entry block: fold it, otherwise `+ 0`
        // offsets make two otherwise identical addresses look unrelated.
        var kv: i64 = 0;
        if (spanConstOfAt(cs, v, &kv)) {
            const r = @addWithOverflow(dst.k, kv *% mul);
            if (r[1] != 0) return false;
            dst.k = r[0];
            return true;
        }
        var one = LinForm{};
        one.vs[0] = v;
        one.cs[0] = 1;
        one.n = 1;
        return spanFormAdd(dst, &one, mul);
    };
    switch (d.op) {
        .const_int => {
            const r = @addWithOverflow(dst.k, d.imm *% mul);
            if (r[1] != 0) return false;
            dst.k = r[0];
            return true;
        },
        .add => return spanFormOfAt(b, cs, d.src1, at, dst, mul, depth + 1) and
            spanFormOfAt(b, cs, d.src2, at, dst, mul, depth + 1),
        .sub => return spanFormOfAt(b, cs, d.src1, at, dst, mul, depth + 1) and
            spanFormOfAt(b, cs, d.src2, at, dst, -%mul, depth + 1),
        .shl => {
            var sh: i64 = 0;
            if (!spanConstOfAt(cs, d.src2, &sh)) return false;
            if (sh < 0 or sh > 12) return false;
            const m = mul *% (@as(i64, 1) << @intCast(sh));
            return spanFormOfAt(b, cs, d.src1, at, dst, m, depth + 1);
        },
        .mul => {
            var c: i64 = 0;
            const other: u16 = if (spanConstOfAt(cs, d.src2, &c)) d.src1 else if (spanConstOfAt(cs, d.src1, &c)) d.src2 else return false;
            if (c < 0 or c > 1 << 20) {
                if ((util.getEnv("LIR_OPTDBG_SPANZ") != null)) std.debug.print("MULC c={d}\n", .{c});
                return false;
            }
            return spanFormOfAt(b, cs, other, at, dst, mul *% c, depth + 1);
        },
        else => {
            var kv: i64 = 0;
            if (spanConstOfAt(cs, v, &kv)) {
                const r = @addWithOverflow(dst.k, kv *% mul);
                if (r[1] != 0) return false;
                dst.k = r[0];
                return true;
            }
            // An opaque vreg: an unknown factor on the base pointer or an index.
            // Handled as a term; two accesses match only if both carry it with
            // the same coefficient.
            var one = LinForm{};
            one.vs[0] = v;
            one.cs[0] = 1;
            one.n = 1;
            return spanFormAdd(dst, &one, mul);
        },
    }
}

fn spanFormsAdjacent(a: *const LinForm, b: *const LinForm, step: i64) bool {
    // Terms with a zero coefficient carry no information and would make two
    // identical addresses look different; compare the non-zero ones only.
    var an: u8 = 0;
    for (a.cs[0..a.n]) |c| {
        if (c != 0) an += 1;
    }
    var bn: u8 = 0;
    for (b.cs[0..b.n]) |c| {
        if (c != 0) bn += 1;
    }
    if (an != bn) return false;
    if (an == 0) {
        const d0 = @subWithOverflow(b.k, a.k);
        return d0[1] == 0 and d0[0] == step;
    }
    for (a.vs[0..a.n], a.cs[0..a.n]) |v, c| {
        if (c == 0) continue;
        var found = false;
        for (b.vs[0..b.n], b.cs[0..b.n]) |v2, c2| {
            if (v != v2) continue;
            if (c != c2) return false;
            found = true;
            break;
        }
        if (!found) return false;
    }
    const d = @subWithOverflow(b.k, a.k);
    if (d[1] != 0) return false;
    return d[0] == step;
}

/// Ops a coalescable run may contain. Everything here is pure: no call, no
/// allocation, no free, no branch, so a guard placed at the start still holds at
/// the last member. Unlike `isCheckTransparentOp` this includes the floating
/// point arithmetic, because a column loop is `load; fmul; fadd; load; ...` and
/// the float ops are exactly what sits between two adjacent accesses.
fn spanPureOp(op: IROp) bool {
    return switch (op) {
        .fmul,
        .fadd,
        .fsub,
        .fdiv,
        .fneg,
        .copy,
        .select,
        .const_int,
        .cmp_eq,
        .cmp_ne,
        .cmp_lt,
        .cmp_le,
        .cmp_gt,
        .cmp_ge,
        .sext8,
        .sext16,
        .sext32,
        .zext8,
        .zext16,
        .zext32,
        => true,
        else => isCheckTransparentOp(op),
    };
}

fn spanCoalesceFn(f: *IRFn) bool {
    const MAX_RUN: usize = 8;
    var cs: SpanConsts = .{};
    spanBuildConsts(f, &cs);
    if ((util.getEnv("LIR_OPTDBG_SPAN") != null)) std.debug.print("SPAN enter blocks={d} term0={s}\n", .{ f.block_count, @tagName(f.blocks[0].insts[f.blocks[0].inst_count - 1].op) });

    for (0..f.block_count) |bi| {
        const b = &f.blocks[bi];
        var ai: usize = 0;
        while (ai < b.inst_count) : (ai += 1) {
            const w0 = spanAccessWidth(&b.insts[ai]) orelse continue;
            if (b.insts[ai].unchecked_access) continue;
            var first = LinForm{};
            if (!spanFormOfAt(b, &cs, b.insts[ai].src1, ai, &first, 1, 0)) continue;

            if ((util.getEnv("LIR_OPTDBG_SPAN") != null)) std.debug.print("SPAN cand ai={d} ok\n", .{ai});
            var run: [MAX_RUN]usize = undefined;
            var run_n: usize = 0;
            run[0] = ai;
            run_n = 1;
            var prev = first;
            var jj: usize = ai + 1;
            while (jj < b.inst_count and run_n < MAX_RUN) : (jj += 1) {
                const nxt = &b.insts[jj];
                const wn = spanAccessWidth(nxt) orelse {
                    if (spanPureOp(nxt.op)) continue;
                    break;
                };
                if (wn != w0 or nxt.unchecked_access) break;
                var nf = LinForm{};
                if (!spanFormOfAt(b, &cs, nxt.src1, jj, &nf, 1, 0)) {
                    if ((util.getEnv("LIR_OPTDBG_SPAN") != null)) std.debug.print("SPAN nf_fail jj={d}\n", .{jj});
                    break;
                }
                if (!spanFormsAdjacent(&prev, &nf, @intCast(w0))) {
                    if ((util.getEnv("LIR_OPTDBG_SPAN") != null)) {
                        std.debug.print("SPAN notadjacent jj={d} prevk={d} nfk={d} prevn={d} nfn={d}\n", .{ jj, prev.k, nf.k, prev.n, nf.n });
                        std.debug.print("  prev:", .{});
                        for (prev.vs[0..prev.n], prev.cs[0..prev.n]) |v, c| std.debug.print(" {d}*{d}", .{ v, c });
                        std.debug.print("\n  nf:", .{});
                        for (nf.vs[0..nf.n], nf.cs[0..nf.n]) |v, c| std.debug.print(" {d}*{d}", .{ v, c });
                        std.debug.print("\n", .{});
                    }
                    break;
                }
                run[run_n] = jj;
                run_n += 1;
                prev = nf;
            }
            if ((util.getEnv("LIR_OPTDBG_SPAN") != null)) {
                std.debug.print("SPAN run ai={d} n={d} k={d}\n  f:", .{ ai, run_n, first.k });
                for (first.vs[0..first.n], first.cs[0..first.n]) |v, c| std.debug.print(" {d}*{d}", .{ v, c });
                std.debug.print("\n", .{});
            }
            if (run_n < 3) continue;

            // Keep the two extreme members checked and drop the ones between
            // them:
            //
            //     guard a+0   (the first access)
            //     x = *(a+8)     unchecked
            //     y = *(a+16)    unchecked
            //     z = *(a+24)    unchecked
            //     guard a+24  (the last access)
            //
            // Sound: the verifier accepts an address only when the 8 bytes at it
            // are inside one live chunk. The first check proves `a >= chunk_lo`,
            // the last proves `a + (n-1)*8 <= chunk_hi`, where `chunk_hi` is the
            // chunk's last full 8-byte slot. Every member address `m` therefore
            // satisfies `chunk_lo <= a <= m <= a + (n-1)*8 <= chunk_hi`, so each
            // member's 8 bytes are in the chunk - which is exactly what its own
            // check would have established. Nothing between the two checks can
            // free or move the block: `spanPureOp` bars calls, and `spanFormOf`
            // requires every address to be `base + index` of the same vregs.
            //
            // This deliberately does NOT emit a `bounds_hoist_guard` for the
            // native backend: that guard is a call, calls drop the SSE cache, and
            // an inline guard placed in a hot loop body measured 2x SLOWER than
            // the per-access checks it replaced. Two existing checks cost two
            // compares each and touch nothing else.
            for (run[1 .. run_n - 1]) |idx| b.insts[idx].unchecked_access = true;
            return true;
        }
    }
    return false;
}

pub fn spanCoalesce(f: *IRFn) bool {
    var changed = false;
    var round: u32 = 0;
    while (round < 24) : (round += 1) {
        if (!spanCoalesceFn(f)) break;
        changed = true;
    }
    return changed;
}

pub fn dedupAccessChecks(module: *IRModule) bool {
    var changed = false;
    var fi: u32 = 0;
    while (fi < module.fn_count) : (fi += 1) {
        if (dedupAccessChecksFn(&module.fns[fi])) changed = true;
    }
    return changed;
}

// ════════════════════════════════════════════════════════════════════════════
// BOUNDS-HOIST — sound access-span hoisting (Issue #2, Option A, of
// docs/CRITICAL_ISSUES_6.md).
//
// The first version of this pass proved only `heap_min <= base <= heap_max` and
// then dropped the per-access checks, so the loop-varying addresses
// `base + i*stride` could walk out of the base chunk and still run unchecked at
// -O2 — a release-only out-of-bounds read/write. It was disabled for exactly
// that reason, and the regression tests for its PoC are still pinned below.
//
// This version proves a *span* instead of a base, and the guard it emits is the
// very verifier the per-access path already trusts for memcpy and slice bounds:
//
//   For a natural loop L entered only through a preheader P that dominates the
//   header h, with a canonical induction variable `iv` that grows by a positive
//   constant `step` and keeps the loop alive only while `iv <= hi` (or `< hi`),
//   every bulk access in L has an address
//
//       base + c*iv + k + ds*d     (c >= 0 and k, ds constants, d and base
//                                   loop-invariant vregs)
//
//   so every byte L can touch through that base lies in
//
//       [ start, start + len )   with
//       start = base + c*lo + k + ds*d
//       len   = c*(hi - lo) + width
//
//   where `lo` is the value `iv` still holds on the edge into the loop. The pass
//   materialises `start` and `len`, emits ONE `bounds_hoist_guard` on the P->h
//   edge — in a fresh block, so the guard runs exactly when the loop is entered
//   and dominates every access — and only then marks the loop's accesses
//   `unchecked_access`. The guard lowers to `__lir_chk_ptr_n(start, len)`
//   (native), `lir_chk_ptr_n` (C) and `resolveSlice` (VM), which accept exactly
//   what a per-access check accepts — the whole range inside one live chunk, or
//   the pointer entirely outside the managed heap — and trap otherwise. An
//   out-of-bounds loop therefore still traps; it traps once, before the first
//   access, instead of at the access.
//
// What the analysis insists on before it rewrites anything:
//   * L is a natural loop (a backedge whose target dominates its source) and P
//     is its only entry, so the new guard block dominates every block of L. No
//     general dominance verifier is needed: the guard's placement is structural.
//   * The body's op set is an allowlist — bulk accesses, @ptr_add, pure
//     arithmetic/comparison/const/copy and local-slot traffic. Any call,
//     allocation, free, memcpy/memset, map/channel/IO, deref or field store,
//     phi or return disqualifies the loop: nothing may invalidate the chunk,
//     alias the buffer, or produce output before a trap the guard would raise.
//   * `iv` has exactly two definitions: the init outside L (dominating h) and
//     one increment in the backedge block, of the form `iv + step` (directly or
//     through a single-def temporary copied back into `iv`), with `step` a
//     positive constant, and no access in that block after the increment. So
//     every access sees an `iv` that passed an `iv <=/< hi` test, and since
//     `iv` only grows, `lo <= iv <= hi` at every access — including a stale
//     `iv` reused from an earlier iteration.
//   * P enters L through the same comparison against the same bound, so
//     `lo <= hi` holds whenever the guard runs; unconditional entry is accepted
//     only when `lo <= hi` is a constant fact.
//   * L has exactly one exit and it is the backedge test, and every proven
//     group has an access in the header or in the backedge block before its
//     exit test. Together those mean the induction variable really does run up
//     to `hi` and the group's widest offset is genuinely touched on the last
//     iteration, so a trapping guard is equivalent to the checked program
//     trapping on that same access. A group whose accesses are confined to a
//     conditional inner block could stop short of that range, making the
//     guard fault a run that never accessed out of bounds. The body
//     allowlist (no IO, no free, no return) means nothing observable happens
//     before that trap either.
//   * Hoisting is per access, not per loop: an address that cannot be bounded
//     is left out of every group and simply keeps its own per-access check.
//   * The guard block is spliced in directly before the header rather than
//     appended, so its jump stays a forward edge: the codegen finds loops with a
//     backward-edge heuristic, and an appended guard block would mark most of
//     the function as a loop body and cost hot loops their registers.
//   * Every offset is affine in `iv` with a non-negative constant coefficient,
//     traced through single-def instructions inside L that dominate the access
//     and loop-invariant leaves (no definition inside L, one definition
//     dominating h — the guard block then reads exactly the value the body
//     reads, because nothing inside L redefines it).
//   * Length arithmetic never wraps. Constant spans fold through
//     `@addWithOverflow`/`@subWithOverflow`/`@mulWithOverflow` and the loop is
//     left fully checked on overflow; runtime spans are built from
//     `@checked_sub`/`@checked_mul`/`@checked_add`, which trap rather than wrap
//     (fail closed — never a silently shortened span).
//   * A provable trip count must reach HOIST_MIN_TRIPS: one verifier call only
//     pays for itself after enough per-access probes disappear. A loop that is
//     too short is still hoisted when its guard can move outward instead.
//
// Guard placement, and moving a guard outward:
//   The guard block is spliced in directly before the header it protects (never
//   appended at the end of the block array, whose backward jump the codegen's
//   loop heuristics would misread) and the preheader's edge is redirected
//   through it, so it runs exactly when the loop is entered and dominates every
//   access.
//
//   A guard proves a property of a *chunk*, and the body allowlist means nothing
//   inside the loop can invalidate one. So when every value the guard reads is
//   also invariant in an enclosing loop E, E's body is held to the same
//   allowlist, and entering E falls through by unconditional jumps to the block
//   that leads into this loop, the identical guard may sit on E's entry edge
//   instead — running once per entry into E rather than once per entry into the
//   inner loop. The last condition is what keeps it honest: an outer guard runs
//   before the inner loop's own entry test, so that test must be a formality
//   (unconditional, or constant-foldable to true), or the guard could fault a
//   run in which the inner loop never executed at all. This is what makes short
//   inner loops worth hoisting: a k-means centroid scan of 8 iterations over an
//   8-element buffer becomes one guard per Lloyd iteration instead of one per
//   point, and its 16 probes per point disappear (measured 2.2x on that
//   workload).
// ════════════════════════════════════════════════════════════════════════════

/// Reported by analyze: 0 = ok, otherwise a reason code (for the explain mode).
pub const BoundsHoistStats = struct {
    loops_considered: u32 = 0,
    loops_hoisted: u32 = 0,
    accesses_rewritten: u32 = 0,
};

pub const ByteFillLowerStats = struct {
    loops_considered: u32 = 0,
    loops_lowered: u32 = 0,
};

/// One verifier call replaces `trips` inline chunk-cache probes, so hoisting
/// only pays for itself from this many provable iterations on. Loops whose
/// bounds are runtime values are not measurable here and are allowed through:
/// their guard still runs once per loop entry.
const HOIST_MIN_TRIPS: i64 = 12;

/// Distinct (base, offset) families one loop may get a guard for.
const HOIST_MAX_GROUPS: usize = 4;

/// Access sites remembered for one loop.
const HOIST_MAX_SITES: usize = 128;

/// Guard-block budget: 4 groups x (offset + length + guard) + terminator.
const HOIST_MAX_NB_INSTS: usize = 48;

/// Definition census of the function: how often each vreg is written, plus the
/// (block, index) of its last definition — only meaningful when `cnt == 1`.
const bhDefs = struct {
    cnt: [MAX_TRACKED_VREGS]u32 = @splat(0),
    blk: [MAX_TRACKED_VREGS]u16 = @splat(0),
    idx: [MAX_TRACKED_VREGS]u16 = @splat(0),
};

/// Constant values of single-definition vregs, folded along the reverse
/// postorder so operands are resolved before their users.
const bhConsts = struct {
    known: [MAX_TRACKED_VREGS]bool = @splat(false),
    val: [MAX_TRACKED_VREGS]i64 = @splat(0),
};

/// A bound, an offset part or a length: `v == 0` means the constant `val`,
/// otherwise the runtime value of one loop-invariant vreg.
const bhSpanValue = struct {
    v: u16 = 0,
    val: i64 = 0,
};

/// An access offset proven to be `c*iv + k + ds*d`.
const bhSpanOffset = struct {
    c: i64 = 0,
    k: i64 = 0,
    d: u16 = 0,
    ds: i64 = 0,
    // A second varying value, for addresses affine in TWO loop variables -
    // `wd[f * D + d]`, an inner product over `f` writing row `d`. The span
    // arithmetic is the same for both: `c*iv + k + ds*d + d2s*d2`. Both extra
    // values are invariant over the loop being proven, so the widest offset is
    // still reached with `iv = hi` and them at their iteration values.
    d2: u16 = 0,
    d2s: i64 = 0,
};

const bhCtx = struct {
    f: *const IRFn,
    cfg: *const CFGInfo,
    defs: *const bhDefs,
    consts: *const bhConsts,
    in_loop: []const bool,
    h: u16,
    /// Block the offset currently being traced has to dominate.
    site: u16 = 0,
    iv: u16 = 0,
};

fn bhAccessWidth(op: IROp) i64 {
    return switch (op) {
        .call_read_byte, .call_write_byte => 1,
        .call_read_u32, .call_write_u32 => 4,
        .call_read_u64, .call_write_u64 => 8,
        // A plain load or store through a pointer is an access like any other.
        // Leaving these out of the site list is why this pass reported
        // `loops_considered=384 loops_hoisted=0` on the decoder: every numeric
        // loop reads its weights with `*p`, so `bhLoopOpAllowed` saw a
        // `deref_load`, refused the body, and no loop was ever proven.
        .deref_load, .load_mem, .deref_store, .store_mem => 8,
        else => 0,
    };
}

/// The address operand of an access, or 0 when the op is not one. Both forms are
/// covered: the builtins carry their address in `args[0]`, a plain load/store in
/// `src1`.
fn bhAccessAddr(inst: *const IRInst) u16 {
    return switch (inst.op) {
        .call_read_byte,
        .call_write_byte,
        .call_read_u32,
        .call_write_u32,
        .call_read_u64,
        .call_write_u64,
        => inst.args[0],
        .deref_load, .load_mem, .deref_store, .store_mem => inst.src1,
        else => 0,
    };
}

/// Ops a loop body may contain while its accesses are being proven. Checked
/// scalar accesses with a supported width are collected separately by
/// `bhAccessWidth`; everything else outside this allowlist — calls, allocation,
/// free, bulk memory ops, map/channel/IO, field accesses, phis and returns —
/// disqualifies the loop because it could invalidate or expose the span proof.
fn bhLoopOpAllowed(op: IROp) bool {
    return switch (op) {
        // An access site, taken out of the body before this list is consulted.
        // (An *unchecked* store would be a different matter - it writes outside
        // whatever range the guard describes - so a body holding one is refused
        // outright; see bhTryLoop step 2a.)
        .deref_load,
        .load_mem,
        .deref_store,
        .store_mem,
        .const_int,
        .const_str,
        .copy,
        .load_local,
        .store_local,
        .jump,
        .cond_jump,
        .call_ptr_add,
        .add,
        .sub,
        .mul,
        .div,
        .udiv,
        .mod,
        .umod,
        .shl,
        .shr,
        .ushr,
        .bit_and,
        .bit_or,
        .bit_xor,
        .bit_not,
        .logic_not,
        .neg,
        .fadd,
        .fsub,
        .fmul,
        .fdiv,
        .fneg,
        .itof,
        .uitof,
        .ftoi,
        .ftou,
        .f32_to_f64,
        .f64_to_f32,
        .sext8,
        .sext16,
        .sext32,
        .zext8,
        .zext16,
        .zext32,
        .select,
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
        => true,
        else => false,
    };
}

fn bhBuildDefs(f: *const IRFn, t: *bhDefs) void {
    @memset(&t.cnt, 0);
    for (0..f.block_count) |bi| {
        const b = &f.blocks[bi];
        for (0..b.inst_count) |ii| {
            const d = b.insts[ii].dest;
            if (d == 0 or d >= MAX_TRACKED_VREGS) continue;
            t.cnt[d] += 1;
            t.blk[d] = @intCast(bi);
            t.idx[d] = @intCast(ii);
        }
    }
}

fn bhBuildConsts(f: *const IRFn, cfg: *const CFGInfo, t: *const bhDefs, c: *bhConsts) void {
    @memset(&c.known, false);
    for (cfg.rpo[0..cfg.rpo_len]) |bi| {
        const b = &f.blocks[bi];
        for (0..b.inst_count) |ii| {
            const inst = b.insts[ii];
            const d = inst.dest;
            if (d == 0 or d >= MAX_TRACKED_VREGS) continue;
            // A vreg written more than once does not have one value, so it can
            // never stand for a constant here.
            if (t.cnt[d] != 1) continue;
            switch (inst.op) {
                .const_int => {
                    c.known[d] = true;
                    c.val[d] = inst.imm;
                },
                .copy => {
                    const s = inst.src1;
                    if (s > 0 and s < MAX_TRACKED_VREGS and c.known[s]) {
                        c.known[d] = true;
                        c.val[d] = c.val[s];
                    }
                },
                .add, .sub, .mul => {
                    const a = inst.src1;
                    const b2 = inst.src2;
                    if (a == 0 or a >= MAX_TRACKED_VREGS or !c.known[a]) continue;
                    if (b2 == 0 or b2 >= MAX_TRACKED_VREGS or !c.known[b2]) continue;
                    const x = c.val[a];
                    const y = c.val[b2];
                    const r = switch (inst.op) {
                        .add => @addWithOverflow(x, y),
                        .sub => @subWithOverflow(x, y),
                        else => @mulWithOverflow(x, y),
                    };
                    if (r[1] != 0) continue; // leave it symbolic, never wrap
                    c.known[d] = true;
                    c.val[d] = r[0];
                },
                else => {},
            }
        }
    }
}

fn bfValueAvailableAt(f: *const IRFn, cfg: *const CFGInfo, defs: *const bhDefs, v: u16, block: u16, before_idx: usize) bool {
    if (v == 0 or v >= MAX_TRACKED_VREGS or defs.cnt[v] != 1) return false;
    const db = defs.blk[v];
    if (db >= f.block_count) return false;
    if (db == block) return defs.idx[v] < before_idx;
    return dominates(cfg, db, block);
}

fn bfCmpForTerm(f: *const IRFn, defs: *const bhDefs, block: u16, term_idx: usize) ?IRInst {
    if (term_idx >= f.blocks[block].inst_count) return null;
    const cond_v = f.blocks[block].insts[term_idx].src1;
    if (cond_v == 0 or cond_v >= MAX_TRACKED_VREGS or defs.cnt[cond_v] != 1) return null;
    if (defs.blk[cond_v] != block or defs.idx[cond_v] >= term_idx) return null;
    const cmp = f.blocks[block].insts[defs.idx[cond_v]];
    if (cmp.op != .cmp_le) return null;
    return cmp;
}

fn bfInstReadsBodyDef(inst: IRInst, body_defs: *const [MAX_TRACKED_VREGS]bool) bool {
    if ((inst.src1 > 0 and inst.src1 < MAX_TRACKED_VREGS and body_defs[inst.src1]) or
        (inst.src2 > 0 and inst.src2 < MAX_TRACKED_VREGS and body_defs[inst.src2]))
    {
        return true;
    }
    for (0..@min(inst.arg_count, inst.args.len)) |ai| {
        const v = inst.args[ai];
        if (v > 0 and v < MAX_TRACKED_VREGS and body_defs[v]) return true;
    }
    return false;
}

fn bfIsBaseAlias(v: u16, aliases: *const [MAX_TRACKED_VREGS]bool) bool {
    return v > 0 and v < MAX_TRACKED_VREGS and aliases[v];
}

fn bfHasInvalidatingCallBefore(f: *const IRFn, cfg: *const CFGInfo, block: u16) bool {
    var can_reach: [MAX_BLOCKS_PER_FN]bool = @splat(false);
    var stack: [MAX_BLOCKS_PER_FN]u16 = undefined;
    var sp: usize = 0;
    can_reach[block] = true;
    stack[sp] = block;
    sp += 1;
    while (sp > 0) {
        sp -= 1;
        const cur = stack[sp];
        for (0..cfg.pred_cnt[cur]) |pi| {
            const pred = cfg.preds[cur][pi];
            if (pred >= f.block_count or can_reach[pred]) continue;
            can_reach[pred] = true;
            stack[sp] = pred;
            sp += 1;
        }
    }
    for (0..f.block_count) |bi| {
        if (!can_reach[bi]) continue;
        const b = &f.blocks[bi];
        for (0..b.inst_count) |ii| {
            switch (b.insts[ii].op) {
                .call, .call_indirect, .call_free, .call_array_free, .call_map_free, .call_syscall => return true,
                else => {},
            }
        }
    }
    return false;
}

fn bfBaseEscapesBeforeLoop(f: *const IRFn, cfg: *const CFGInfo, block: u16, base: u16) bool {
    if (block >= f.block_count or base == 0 or base >= MAX_TRACKED_VREGS) return true;

    var can_reach: [MAX_BLOCKS_PER_FN]bool = @splat(false);
    var stack: [MAX_BLOCKS_PER_FN]u16 = undefined;
    var sp: usize = 0;
    can_reach[block] = true;
    stack[sp] = block;
    sp += 1;
    while (sp > 0) {
        sp -= 1;
        const cur = stack[sp];
        for (0..cfg.pred_cnt[cur]) |pi| {
            const pred = cfg.preds[cur][pi];
            if (pred >= f.block_count or can_reach[pred]) continue;
            can_reach[pred] = true;
            stack[sp] = pred;
            sp += 1;
        }
    }

    // Track pointer values that are only copied or offset before the loop. A
    // bounded fixpoint fails closed rather than treating an untraced value as
    // non-aliasing. This catches a base pointer hidden behind a copy/phi before
    // it is published to a thread, global store, or retaining builtin.
    var aliases: [MAX_TRACKED_VREGS]bool = @splat(false);
    aliases[base] = true;
    var changed = true;
    var round: u32 = 0;
    while (changed and round < 16) : (round += 1) {
        changed = false;
        for (0..f.block_count) |bi| {
            if (!can_reach[bi]) continue;
            const b = &f.blocks[bi];
            for (0..b.inst_count) |ii| {
                const inst = b.insts[ii];
                if (inst.dest == 0 or inst.dest >= MAX_TRACKED_VREGS or aliases[inst.dest] or
                    !bfInstReadsBodyDef(inst, &aliases))
                {
                    continue;
                }
                switch (inst.op) {
                    .copy, .call_ptr_add, .add, .sub, .phi, .select => {
                        aliases[inst.dest] = true;
                        changed = true;
                    },
                    else => {},
                }
            }
        }
    }
    if (changed) return true;

    // Before the fill, an escaped alias could be observed concurrently. The
    // only allowed uses are pure pointer derivations and byte accesses through
    // the pointer; all other uses are rejected conservatively.
    for (0..f.block_count) |bi| {
        if (!can_reach[bi]) continue;
        const b = &f.blocks[bi];
        for (0..b.inst_count) |ii| {
            const inst = b.insts[ii];
            if (!bfInstReadsBodyDef(inst, &aliases)) continue;
            switch (inst.op) {
                .copy, .call_ptr_add, .add, .sub, .phi, .select => {},
                .call_read_byte => {
                    if (inst.arg_count < 1 or !bfIsBaseAlias(inst.args[0], &aliases)) return true;
                    for (1..@min(inst.arg_count, inst.args.len)) |ai| {
                        if (bfIsBaseAlias(inst.args[ai], &aliases)) return true;
                    }
                    if (bfIsBaseAlias(inst.src1, &aliases) or bfIsBaseAlias(inst.src2, &aliases)) return true;
                },
                .call_write_byte => {
                    if (inst.arg_count < 2 or !bfIsBaseAlias(inst.args[0], &aliases)) return true;
                    if (bfIsBaseAlias(inst.args[1], &aliases) or bfIsBaseAlias(inst.src1, &aliases) or
                        bfIsBaseAlias(inst.src2, &aliases))
                    {
                        return true;
                    }
                    for (2..@min(inst.arg_count, inst.args.len)) |ai| {
                        if (bfIsBaseAlias(inst.args[ai], &aliases)) return true;
                    }
                },
                else => return true,
            }
        }
    }
    return false;
}

fn bfMallocConstSize(f: *const IRFn, defs: *const bhDefs, consts: *const bhConsts, base: u16) ?i64 {
    if (base == 0 or base >= MAX_TRACKED_VREGS or defs.cnt[base] != 1) return null;
    const db = defs.blk[base];
    if (db >= f.block_count) return null;
    const alloc = f.blocks[db].insts[defs.idx[base]];
    if (alloc.op != .call_malloc or alloc.struct_alloc or alloc.arg_count < 1) return null;
    const size_v = alloc.args[0];
    if (size_v == 0 or size_v >= MAX_TRACKED_VREGS or !consts.known[size_v]) return null;
    return consts.val[size_v];
}

/// Replace only the narrow rotated form
///
///     i = 0; if (i <= hi) { do { base[i] = byte; i = i + 1; } while (i <= hi); }
///
/// with one checked `call_memset`. A direct malloc and constant size prove the
/// entire byte range is a live allocation, while the zero start, unit step and
/// non-overflowing bound prove the exact sequence of stores. This avoids moving
/// a trap or side effect across any observable body operation: the loop contains
/// only this one store and induction-variable arithmetic.
fn bfTryLowerConstantByteFillLoop(
    f: *IRFn,
    cfg: *const CFGInfo,
    defs: *const bhDefs,
    consts: *const bhConsts,
    st: *ByteFillLowerStats,
    h: u16,
) bool {
    if (h >= f.block_count) return false;
    const body = &f.blocks[h];
    if (body.inst_count < 5) return false;
    const body_term_idx: usize = body.inst_count - 1;
    const body_term = body.insts[body_term_idx];
    if (body_term.op != .cond_jump or body_term.target_block != h or
        body_term.alt_block >= f.block_count or body_term.alt_block == h)
    {
        return false;
    }
    const exit: u16 = body_term.alt_block;
    const body_cmp = bfCmpForTerm(f, defs, h, body_term_idx) orelse return false;

    // A single outside predecessor is the initial test. Its true edge enters
    // the loop; the same false edge as the backedge exits it.
    var pre: ?u16 = null;
    var outside_preds: u32 = 0;
    for (0..cfg.pred_cnt[h]) |pi| {
        const pred = cfg.preds[h][pi];
        if (pred == h) continue;
        outside_preds += 1;
        pre = pred;
    }
    if (outside_preds != 1 or pre == null) return false;
    const pre_b = pre.?;
    if (pre_b >= f.block_count or pre_b == h or !dominates(cfg, pre_b, h)) return false;
    const entry = &f.blocks[pre_b];
    if (entry.inst_count < 2 or @as(u32, entry.inst_count) + 2 > MAX_INSTS_PER_BLOCK) return false;
    const entry_term_idx: usize = entry.inst_count - 1;
    const entry_term = entry.insts[entry_term_idx];
    if (entry_term.op != .cond_jump or entry_term.target_block != h or entry_term.alt_block != exit) return false;
    const entry_cmp = bfCmpForTerm(f, defs, pre_b, entry_term_idx) orelse return false;

    const iv = entry_cmp.src1;
    const hi_v = entry_cmp.src2;
    if (iv == 0 or iv >= MAX_TRACKED_VREGS or body_cmp.src1 != iv or body_cmp.src2 != hi_v) return false;
    if (hi_v == 0 or hi_v >= MAX_TRACKED_VREGS or !consts.known[hi_v]) return false;
    const hi = consts.val[hi_v];
    if (hi < 0 or hi == std.math.maxInt(i64)) return false;
    const len = hi + 1;

    const entry_cmp_idx: usize = defs.idx[entry_term.src1];
    if (entry_cmp_idx >= entry_term_idx or !bfValueAvailableAt(f, cfg, defs, hi_v, pre_b, entry_cmp_idx)) return false;
    if (entry_cmp.src1 != iv or entry_cmp.src2 != hi_v) return false;

    // The induction variable has exactly one zero initializer and one unit
    // increment. Requiring exactly two definitions rules out hidden updates.
    if (defs.cnt[iv] != 2) return false;
    var init_idx: ?usize = null;
    var update_idx: ?usize = null;
    for (0..f.block_count) |bi| {
        const b = &f.blocks[bi];
        for (0..b.inst_count) |ii| {
            if (b.insts[ii].dest != iv) continue;
            if (bi == pre_b) {
                if (init_idx != null) return false;
                init_idx = ii;
            } else if (bi == h) {
                if (update_idx != null) return false;
                update_idx = ii;
            } else return false;
        }
    }
    if (init_idx == null or update_idx == null or init_idx.? >= entry_cmp_idx) return false;
    const init = entry.insts[init_idx.?];
    switch (init.op) {
        .const_int => if (init.imm != 0) return false,
        .copy => {
            const init_src = init.src1;
            if (init_src == 0 or init_src >= MAX_TRACKED_VREGS or !consts.known[init_src] or
                consts.val[init_src] != 0 or !bfValueAvailableAt(f, cfg, defs, init_src, pre_b, init_idx.?))
            {
                return false;
            }
        },
        else => return false,
    }

    var ptr_add_idx: ?usize = null;
    var store_idx: ?usize = null;
    var add_idx: ?usize = null;
    var cmp_idx: ?usize = null;
    var update_copy_idx: ?usize = null;
    var addr_v: u16 = 0;
    var base_v: u16 = 0;
    var value_v: u16 = 0;
    var next_v: u16 = 0;
    var step_v: u16 = 0;

    for (0..body_term_idx) |ii| {
        const inst = body.insts[ii];
        switch (inst.op) {
            .call_ptr_add => {
                if (ptr_add_idx != null or inst.arg_count < 2 or inst.dest == 0) return false;
                ptr_add_idx = ii;
                addr_v = inst.dest;
                base_v = inst.args[0];
                if (inst.args[1] != iv) return false;
            },
            .call_write_byte => {
                if (store_idx != null or inst.dest != 0 or inst.arg_count < 2) return false;
                store_idx = ii;
                if (inst.unchecked_access) return false;
                if (inst.args[0] == 0) return false;
                value_v = inst.args[1];
            },
            .add => {
                if (add_idx != null or inst.dest == 0) return false;
                add_idx = ii;
                next_v = inst.dest;
                if (inst.src1 == iv) {
                    step_v = inst.src2;
                } else if (inst.src2 == iv) {
                    step_v = inst.src1;
                } else return false;
            },
            .copy => {
                if (inst.dest == iv) {
                    if (update_copy_idx != null) return false;
                    update_copy_idx = ii;
                    if (inst.src1 == 0) return false;
                    if (next_v != 0 and inst.src1 != next_v) return false;
                    next_v = inst.src1;
                } else return false;
            },
            .cmp_le => {
                if (cmp_idx != null) return false;
                cmp_idx = ii;
            },
            .const_int => {},
            else => return false,
        }
    }
    if (ptr_add_idx == null or store_idx == null or add_idx == null or cmp_idx == null or update_copy_idx == null) return false;
    if (ptr_add_idx.? >= store_idx.? or store_idx.? >= add_idx.? or add_idx.? >= update_copy_idx.? or
        update_copy_idx.? >= cmp_idx.? or cmp_idx.? >= body_term_idx)
    {
        return false;
    }
    if (body_cmp.src1 != iv or body_cmp.src2 != hi_v or body.insts[cmp_idx.?].dest != body_term.src1) return false;
    const ptr_add = body.insts[ptr_add_idx.?];
    const store = body.insts[store_idx.?];
    if (ptr_add.dest != store.args[0] or ptr_add.args[0] != base_v or ptr_add.args[1] != iv) return false;
    if (addr_v == 0 or addr_v >= MAX_TRACKED_VREGS or next_v == 0 or next_v >= MAX_TRACKED_VREGS) return false;
    if (defs.cnt[addr_v] != 1 or defs.blk[addr_v] != h or @as(usize, defs.idx[addr_v]) != ptr_add_idx.?) return false;
    if (defs.cnt[next_v] != 1 or defs.blk[next_v] != h or @as(usize, defs.idx[next_v]) != add_idx.?) return false;
    if (@as(usize, defs.idx[iv]) != update_idx.?) return false;
    if (step_v == 0 or step_v >= MAX_TRACKED_VREGS or !consts.known[step_v] or consts.val[step_v] != 1) return false;
    if (value_v == 0 or value_v >= MAX_TRACKED_VREGS or !consts.known[value_v] or
        !bfValueAvailableAt(f, cfg, defs, value_v, pre_b, entry_term_idx))
    {
        return false;
    }
    if (base_v == 0 or base_v >= MAX_TRACKED_VREGS or !bfValueAvailableAt(f, cfg, defs, base_v, pre_b, entry_term_idx)) return false;

    // Every value produced only by the loop must be dead after it. The initial
    // value of `iv` is allowed in the entry block, where it controls the first
    // condition; it must not escape to a later block.
    var body_defs: [MAX_TRACKED_VREGS]bool = @splat(false);
    for (0..body_term_idx) |ii| {
        const d = body.insts[ii].dest;
        if (d == 0) continue;
        if (d >= MAX_TRACKED_VREGS) return false;
        body_defs[d] = true;
    }
    for (0..f.block_count) |bi| {
        if (bi == h or bi == pre_b) continue;
        const b = &f.blocks[bi];
        for (0..b.inst_count) |ii| {
            if (bfInstReadsBodyDef(b.insts[ii], &body_defs)) return false;
        }
    }
    // The byte-fill instruction performs the same chunk-range check for the
    // full allocation that the per-store loop performs for each address.
    if (bfHasInvalidatingCallBefore(f, cfg, pre_b) or bfBaseEscapesBeforeLoop(f, cfg, pre_b, base_v)) return false;
    const alloc_size = bfMallocConstSize(f, defs, consts, base_v) orelse return false;
    if (alloc_size < len) return false;

    // A phi at the continuation could depend on the loop's final induction
    // value, which this transform intentionally does not synthesize.
    for (0..f.blocks[exit].inst_count) |ii| {
        if (f.blocks[exit].insts[ii].op == .phi) return false;
    }

    const len_v_u32: u32 = f.vreg_count;
    if (len_v_u32 == 0 or len_v_u32 >= MAX_TRACKED_VREGS or len_v_u32 >= std.math.maxInt(u16)) return false;
    const len_v: u16 = @intCast(len_v_u32);
    const old_pre_count: usize = entry.inst_count;

    entry.insts[old_pre_count - 1] = .{ .op = .const_int, .dest = len_v, .imm = len };
    entry.insts[old_pre_count] = .{
        .op = .call_memset,
        .args = .{ base_v, value_v, len_v, 0, 0, 0, 0, 0 },
        .arg_count = 3,
    };
    entry.insts[old_pre_count + 1] = .{ .op = .jump, .target_block = exit };
    entry.inst_count += 2;
    f.vreg_count += 1;
    body.insts[0] = .{ .op = .jump, .target_block = exit };
    body.inst_count = 1;
    st.loops_lowered += 1;
    return true;
}

fn lowerConstantByteFillLoopsFn(f: *IRFn, st: *ByteFillLowerStats) bool {
    if (f.block_count < 3) return false;
    var changed = false;
    var round: u32 = 0;
    while (round < 8) : (round += 1) {
        var cfg: CFGInfo = .{};
        buildCFGInfo(f, &cfg);
        if (cfg.pred_overflow or cfg.rpo_len == 0) break;
        var defs: bhDefs = .{};
        var consts: bhConsts = .{};
        bhBuildDefs(f, &defs);
        bhBuildConsts(f, &cfg, &defs, &consts);
        var lowered = false;
        for (0..f.block_count) |bi| {
            const block = &f.blocks[bi];
            if (block.inst_count == 0) continue;
            const term = block.insts[block.inst_count - 1];
            if (term.op != .cond_jump or term.target_block != bi) continue;
            st.loops_considered += 1;
            if (bfTryLowerConstantByteFillLoop(f, &cfg, &defs, &consts, st, @intCast(bi))) {
                lowered = true;
                changed = true;
                break;
            }
        }
        if (!lowered) break;
    }
    return changed;
}

pub fn lowerConstantByteFillLoops(module: *IRModule, stats: ?*ByteFillLowerStats) bool {
    var local = ByteFillLowerStats{};
    var changed = false;
    for (0..module.fn_count) |fi| {
        if (lowerConstantByteFillLoopsFn(&module.fns[fi], &local)) changed = true;
    }
    if (stats) |s| s.* = local;
    return changed;
}

/// One value for the whole loop: every definition lives outside L and at least
/// one of them dominates the header, so the guard block — whose only predecessor
/// is the preheader — reads exactly what the body will read.
fn bhInvariant(ctx: *const bhCtx, v: u16) bool {
    if (v == 0 or v >= MAX_TRACKED_VREGS) return false;
    if (ctx.defs.cnt[v] == 0) return false;
    var saw_dom = false;
    for (0..ctx.f.block_count) |bi| {
        const b = &ctx.f.blocks[bi];
        for (0..b.inst_count) |ii| {
            if (b.insts[ii].dest != v) continue;
            if (ctx.in_loop[@intCast(bi)]) return false;
            if (dominates(ctx.cfg, @intCast(bi), ctx.h)) saw_dom = true;
        }
    }
    return saw_dom;
}

/// Exactly one definition in the function, outside L, dominating the header.
/// Used for values the *entry test* relied on, where a second definition could
/// change the bound between the test and the guard.
fn bhStable(ctx: *const bhCtx, v: u16) bool {
    if (v == 0 or v >= MAX_TRACKED_VREGS) return false;
    if (ctx.consts.known[v]) return true;
    if (ctx.defs.cnt[v] != 1) return false;
    const db = ctx.defs.blk[v];
    if (db >= ctx.f.block_count or ctx.in_loop[db]) return false;
    return dominates(ctx.cfg, db, ctx.h);
}

const bhOffsetTerms = struct { d: u16, ds: i64, d2: u16, d2s: i64 };

/// Add `v * coeff` to one of the two varying slots of an offset, folding it into
/// a term already present.
fn bhAddTerm(t: *bhOffsetTerms, v: u16, coeff: i64, first: bool) bool {
    if (v == 0) return true;
    if (t.d == v) {
        const sum = @addWithOverflow(t.ds, coeff);
        if (sum[1] != 0) return false;
        t.ds = sum[0];
        return true;
    }
    if (t.d2 == v) {
        const sum = @addWithOverflow(t.d2s, coeff);
        if (sum[1] != 0) return false;
        t.d2s = sum[0];
        return true;
    }
    if (first) {
        if (t.d != 0 and t.ds != 0) return false;
        t.d = v;
        t.ds = coeff;
        return true;
    }
    if (t.d2 != 0 and t.d2s != 0) return false;
    t.d2 = v;
    t.d2s = coeff;
    return true;
}

fn bhMergeOffset(a: bhSpanOffset, b: bhSpanOffset, neg_b: bool, out: *bhSpanOffset) bool {
    const sgn: i64 = if (neg_b) -1 else 1;
    const bc = @mulWithOverflow(b.c, sgn);
    if (bc[1] != 0) return false;
    const bk = @mulWithOverflow(b.k, sgn);
    if (bk[1] != 0) return false;
    const bds = @mulWithOverflow(b.ds, sgn);
    if (bds[1] != 0) return false;
    const c = @addWithOverflow(a.c, bc[0]);
    if (c[1] != 0) return false;
    const k = @addWithOverflow(a.k, bk[0]);
    if (k[1] != 0) return false;
    const bd2s = @mulWithOverflow(b.d2s, sgn);
    if (bd2s[1] != 0) return false;
    var term = bhOffsetTerms{ .d = a.d, .ds = a.ds, .d2 = a.d2, .d2s = a.d2s };
    if (!bhAddTerm(&term, b.d, bds[0], true)) return false;
    if (!bhAddTerm(&term, b.d2, bd2s[0], false)) return false;
    if (c[0] < 0) return false; // a shrinking offset has no [lo,hi] start
    out.* = .{ .c = c[0], .k = k[0], .d = term.d, .ds = term.ds, .d2 = term.d2, .d2s = term.d2s };
    return true;
}

/// Prove `v` to be `c*iv + k + ds*d` at the current access site.
fn bhAnalyzeOffset(ctx: *const bhCtx, v: u16, depth: u32, out: *bhSpanOffset) bool {
    if (depth > 12) return false;
    if (v == 0 or v >= MAX_TRACKED_VREGS) return false;
    if (v == ctx.iv) {
        out.* = .{ .c = 1 };
        return true;
    }
    if (ctx.consts.known[v]) {
        out.* = .{ .k = ctx.consts.val[v] };
        return true;
    }
    if (ctx.defs.cnt[v] != 1) {
        if (!bhInvariant(ctx, v)) return false;
        out.* = .{ .d = v, .ds = 1 };
        return true;
    }
    const db = ctx.defs.blk[v];
    if (db >= ctx.f.block_count) return false;
    if (!ctx.in_loop[db]) {
        if (!bhInvariant(ctx, v)) return false;
        out.* = .{ .d = v, .ds = 1 };
        return true;
    }
    // A definition inside the loop must dominate the access: that rules out
    // reading the expression before it was ever computed. (A value carried over
    // from an earlier iteration is still fine — `iv` is monotone, so every
    // value it ever held lies in [lo, hi].)
    if (!dominates(ctx.cfg, db, ctx.site)) return false;
    const di = ctx.f.blocks[db].insts[ctx.defs.idx[v]];
    var a: bhSpanOffset = .{};
    var b: bhSpanOffset = .{};
    switch (di.op) {
        .copy => return bhAnalyzeOffset(ctx, di.src1, depth + 1, out),
        .add => {
            if (!bhAnalyzeOffset(ctx, di.src1, depth + 1, &a)) return false;
            if (!bhAnalyzeOffset(ctx, di.src2, depth + 1, &b)) return false;
            return bhMergeOffset(a, b, false, out);
        },
        .sub => {
            if (!bhAnalyzeOffset(ctx, di.src1, depth + 1, &a)) return false;
            if (!bhAnalyzeOffset(ctx, di.src2, depth + 1, &b)) return false;
            return bhMergeOffset(a, b, true, out);
        },
        .mul => {
            if (!bhAnalyzeOffset(ctx, di.src1, depth + 1, &a)) return false;
            if (!bhAnalyzeOffset(ctx, di.src2, depth + 1, &b)) return false;
            const a_const = a.c == 0 and a.d == 0;
            const b_const = b.c == 0 and b.d == 0;
            if (a_const == b_const) return false; // both or neither: not affine
            const scale: i64 = if (a_const) a.k else b.k;
            const other: bhSpanOffset = if (a_const) b else a;
            const rc = @mulWithOverflow(other.c, scale);
            if (rc[1] != 0) return false;
            const rk = @mulWithOverflow(other.k, scale);
            if (rk[1] != 0) return false;
            const rds = @mulWithOverflow(other.ds, scale);
            if (rds[1] != 0) return false;
            if (rc[0] < 0) return false;
            const rd2s = @mulWithOverflow(other.d2s, scale);
            if (rd2s[1] != 0) return false;
            out.* = .{ .c = rc[0], .k = rk[0], .d = other.d, .ds = rds[0], .d2 = other.d2, .d2s = rd2s[0] };
            return true;
        },
        .shl => {
            // Strength reduction turns `iv * 8` into `iv << 3`, so a shift by a
            // constant is the same affine scaling. The amount must be the
            // constant side: `k << iv` grows exponentially, not affinely.
            if (!bhAnalyzeOffset(ctx, di.src2, depth + 1, &b)) return false;
            if (b.c != 0 or b.d != 0 or b.k < 0 or b.k > 62) return false;
            if (!bhAnalyzeOffset(ctx, di.src1, depth + 1, &a)) return false;
            const scale: i64 = @as(i64, 1) << @intCast(b.k);
            const rc = @mulWithOverflow(a.c, scale);
            if (rc[1] != 0) return false;
            const rk = @mulWithOverflow(a.k, scale);
            if (rk[1] != 0) return false;
            const rds = @mulWithOverflow(a.ds, scale);
            if (rds[1] != 0) return false;
            if (rc[0] < 0) return false;
            const rd2s2 = @mulWithOverflow(a.d2s, scale);
            if (rd2s2[1] != 0) return false;
            out.* = .{ .c = rc[0], .k = rk[0], .d = a.d, .ds = rds[0], .d2 = a.d2, .d2s = rd2s2[0] };
            return true;
        },
        else => return false,
    }
}

// ── guard-block emission helpers ────────────────────────────────────────────

fn bhNbPush(nb: *[HOIST_MAX_NB_INSTS]IRInst, n: *usize, inst: IRInst) bool {
    if (n.* >= nb.len) return false;
    nb[n.*] = inst;
    n.* += 1;
    return true;
}

/// A fresh vreg, or 0 once the tracked range is exhausted (Issue #5: vreg
/// overflow must never wrap silently).
fn bhNbFresh(next_v: *u32) u16 {
    if (next_v.* + 1 >= MAX_TRACKED_VREGS) return 0;
    const v: u16 = @intCast(next_v.*);
    next_v.* += 1;
    return v;
}

fn bhNbValue(
    nb: *[HOIST_MAX_NB_INSTS]IRInst,
    n: *usize,
    next_v: *u32,
    sv: bhSpanValue,
) ?u16 {
    if (sv.v != 0) return sv.v;
    const d = bhNbFresh(next_v);
    if (d == 0) return null;
    if (!bhNbPush(nb, n, .{ .op = .const_int, .dest = d, .imm = sv.val })) return null;
    return d;
}

/// `a op b` with both operands materialised, folding to a constant when it can.
/// Returns null on overflow or a full guard block — the caller then leaves the
/// loop fully checked instead of emitting a shortened span.
fn bhNbChecked(
    nb: *[HOIST_MAX_NB_INSTS]IRInst,
    n: *usize,
    next_v: *u32,
    op: IROp,
    a: bhSpanValue,
    b: bhSpanValue,
) ?bhSpanValue {
    if (a.v == 0 and b.v == 0) {
        const r = switch (op) {
            .call_checked_add => @addWithOverflow(a.val, b.val),
            .call_checked_sub => @subWithOverflow(a.val, b.val),
            .call_checked_mul => @mulWithOverflow(a.val, b.val),
            else => return null,
        };
        if (r[1] != 0) return null;
        return bhSpanValue{ .val = r[0] };
    }
    const av = bhNbValue(nb, n, next_v, a) orelse return null;
    const bv = bhNbValue(nb, n, next_v, b) orelse return null;
    const d = bhNbFresh(next_v);
    if (d == 0) return null;
    if (!bhNbPush(nb, n, .{
        .op = op,
        .dest = d,
        .args = .{ av, bv, 0, 0, 0, 0, 0, 0 },
        .arg_count = 2,
    })) return null;
    return bhSpanValue{ .v = d };
}

/// The blocks of the natural loop of `back_src -> h`, or false if it does not
/// fit. `in_set` is cleared over the function's blocks first.
fn bhNaturalLoop(
    f: *const IRFn,
    cfg: *const CFGInfo,
    h: u16,
    back_src: u16,
    in_set: []bool,
    blocks: []u16,
    n: *usize,
) bool {
    @memset(in_set[0..f.block_count], false);
    n.* = 0;
    if (h >= f.block_count or back_src >= f.block_count) return false;
    in_set[h] = true;
    blocks[n.*] = h;
    n.* += 1;
    if (back_src == h) return true;
    var stack: [MAX_BLOCKS_PER_FN]u16 = undefined;
    var sp: usize = 0;
    in_set[back_src] = true;
    blocks[n.*] = back_src;
    n.* += 1;
    stack[sp] = back_src;
    sp += 1;
    while (sp > 0) {
        sp -= 1;
        const cur = stack[sp];
        for (0..cfg.pred_cnt[cur]) |pi| {
            const p = cfg.preds[cur][pi];
            if (p >= f.block_count or in_set[p]) continue;
            if (n.* >= blocks.len or sp >= stack.len) return false;
            in_set[p] = true;
            blocks[n.*] = p;
            n.* += 1;
            stack[sp] = p;
            sp += 1;
        }
    }
    return true;
}

/// The single block outside the loop that reaches it, when there is exactly one
/// and it dominates the header. Any outside edge into a block other than the
/// header disqualifies the loop: the guard would not dominate those accesses.
fn bhUniquePreheader(
    f: *const IRFn,
    cfg: *const CFGInfo,
    in_set: []const bool,
    header: u16,
) ?u16 {
    var pre: i32 = -1;
    for (0..f.block_count) |bi| {
        if (!in_set[@intCast(bi)]) continue;
        for (0..cfg.pred_cnt[bi]) |pi| {
            const p = cfg.preds[bi][pi];
            if (p >= f.block_count or in_set[p]) continue;
            if (bi != header) return null;
            if (pre == -1) {
                pre = @intCast(p);
            } else if (pre != @as(i32, @intCast(p))) {
                return null;
            }
        }
    }
    if (pre < 0) return null;
    const p16: u16 = @intCast(pre);
    if (!dominates(cfg, p16, header)) return null;
    if (f.blocks[p16].inst_count == 0) return null;
    return p16;
}

/// An enclosing natural loop, plus the preheader a guard block would be spliced
/// in front of.
const bhEnclosing = struct {
    header: u16 = 0,
    pre: u16 = 0,
    in_set: [MAX_BLOCKS_PER_FN]bool = @splat(false),
    n: usize = 0,
};

/// The innermost natural loop that strictly contains `cur` and has a usable
/// preheader. The preheader must sit *before* the header in the block array so
/// the spliced guard block keeps jumping forward (see the placement note in
/// bhTryLoop).
fn bhFindEnclosing(
    f: *const IRFn,
    cfg: *const CFGInfo,
    cur: []const bool,
    out: *bhEnclosing,
) bool {
    var cur_n: usize = 0;
    for (0..f.block_count) |bi| {
        if (cur[bi]) cur_n += 1;
    }
    var tmp_in: [MAX_BLOCKS_PER_FN]bool = undefined;
    var tmp_blocks: [MAX_BLOCKS_PER_FN]u16 = undefined;
    var found = false;
    for (0..f.block_count) |bi| {
        var succs: [2]u16 = .{ 0, 0 };
        const ns = getSuccs(&f.blocks[bi], &succs);
        for (succs[0..ns]) |hs| {
            if (hs >= f.block_count) continue;
            if (!dominates(cfg, hs, @intCast(bi))) continue; // not a backedge
            var n: usize = 0;
            if (!bhNaturalLoop(f, cfg, hs, @intCast(bi), &tmp_in, &tmp_blocks, &n)) continue;
            if (n <= cur_n) continue; // must strictly contain the inner loop
            if (found and n >= out.n) continue; // keep the innermost
            var contains = true;
            for (0..f.block_count) |k| {
                if (cur[k] and !tmp_in[k]) {
                    contains = false;
                    break;
                }
            }
            if (!contains) continue;
            const pre = bhUniquePreheader(f, cfg, &tmp_in, hs) orelse continue;
            if (pre >= hs) continue;
            out.header = hs;
            out.pre = pre;
            out.n = n;
            @memcpy(out.in_set[0..f.block_count], tmp_in[0..f.block_count]);
            found = true;
        }
    }
    return found;
}

/// Whether a guard block built for an inner loop may run on `enc`'s entry edge
/// instead. Three things have to hold:
///
///   * `enc`'s body is held to the same op allowlist as the inner loop's, so
///     nothing between the guard and the accesses can free, resize, move or
///     alias a chunk — the proof the guard establishes still holds when the
///     accesses finally run. A guard block already spliced inside `enc` is
///     allowed: it only checks.
///   * Every value the guard reads is invariant in `enc`, so the guard computes
///     the same start and length it would have computed on the inner edge.
///   * Entering `enc` falls through, by unconditional jumps only, to `reach` —
///     the block that leads into the inner loop. Without that the inner loop
///     could be skipped for a whole `enc` iteration, and a guard covering a
///     range the run never touches could fault a program that was fine.
fn bhCanRelocate(
    f: *const IRFn,
    cfg: *const CFGInfo,
    defs: *const bhDefs,
    consts: *const bhConsts,
    enc: *const bhEnclosing,
    nb: []const IRInst,
    vreg_floor: u16,
    reach: u16,
) bool {
    for (0..f.block_count) |bi| {
        if (!enc.in_set[@intCast(bi)]) continue;
        const b = &f.blocks[bi];
        for (0..b.inst_count) |ii| {
            const op = b.insts[ii].op;
            if (bhAccessWidth(op) != 0) continue;
            if (op == .bounds_hoist_guard) continue;
            if (!bhLoopOpAllowed(op)) return false;
        }
    }
    var ctx = bhCtx{
        .f = f,
        .cfg = cfg,
        .defs = defs,
        .consts = consts,
        .in_loop = &enc.in_set,
        .h = enc.header,
    };
    for (nb) |inst| {
        for (inst.args[0..@min(inst.arg_count, inst.args.len)]) |a| {
            if (a == 0 or a >= vreg_floor) continue; // defined in the guard block
            if (!bhInvariant(&ctx, a)) return false;
        }
    }
    var cur_b: u16 = enc.header;
    for (0..MAX_BLOCKS_PER_FN) |_| {
        if (cur_b == reach) return true;
        if (cur_b >= f.block_count) return false;
        const b = &f.blocks[cur_b];
        if (b.inst_count == 0) return false;
        const term = b.insts[b.inst_count - 1];
        if (term.op != .jump) return false;
        cur_b = term.target_block;
    }
    return false;
}

/// Whether leaving the preheader always falls into the loop: either an
/// unconditional jump, or a test whose operands fold to true. A guard that
/// moves out to an enclosing loop runs *before* this test, so the test has to be
/// a formality — otherwise the outer guard could fault a run in which the inner
/// loop never executed at all.
fn bhEntryAlwaysTaken(
    f: *const IRFn,
    defs: *const bhDefs,
    consts: *const bhConsts,
    pre_b: u16,
    h: u16,
    iv: u16,
    lo_const: ?i64,
) bool {
    const b = &f.blocks[pre_b];
    if (b.inst_count == 0) return false;
    const term = b.insts[b.inst_count - 1];
    if (term.op == .jump) return term.target_block == h;
    if (term.op != .cond_jump) return false;
    if (term.target_block != h or term.alt_block == h) return false;
    const cv = term.src1;
    if (cv == 0 or cv >= MAX_TRACKED_VREGS or defs.cnt[cv] != 1) return false;
    if (defs.blk[cv] >= f.block_count) return false;
    const ci = f.blocks[defs.blk[cv]].insts[defs.idx[cv]];
    // At the preheader's test the induction variable still holds its initial
    // value — it has exactly one definition outside the loop — so a proven
    // constant init stands in for it here.
    var x: i64 = undefined;
    var y: i64 = undefined;
    {
        const a = ci.src1;
        const b2 = ci.src2;
        if (a == 0 or a >= MAX_TRACKED_VREGS or b2 == 0 or b2 >= MAX_TRACKED_VREGS) return false;
        if (a == iv) {
            x = lo_const orelse return false;
        } else if (consts.known[a]) {
            x = consts.val[a];
        } else return false;
        if (b2 == iv) {
            y = lo_const orelse return false;
        } else if (consts.known[b2]) {
            y = consts.val[b2];
        } else return false;
    }
    return switch (ci.op) {
        .cmp_le => x <= y,
        .cmp_lt => x < y,
        .cmp_ge => x >= y,
        .cmp_gt => x > y,
        .cmp_eq => x == y,
        .cmp_ne => x != y,
        else => false,
    };
}

/// True when block `b` is a pure trap sink: its only instruction is
/// `unreachable_trap`, and it has no successors. Such a block represents a
/// fault rather than a control-flow exit, so it does not consume one of a
/// loop's allowed exits and cannot short-circuit the induction variable's run
/// to `hi`.
fn bhIsTrapBlock(f: *const IRFn, b: u16) bool {
    if (b >= f.block_count) return false;
    const blk = &f.blocks[b];
    if (blk.inst_count != 1) return false;
    if (blk.insts[0].op != .unreachable_trap) return false;
    // A trap block must not branch anywhere.
    var succs: [2]u16 = .{ 0, 0 };
    return getSuccs(blk, &succs) == 0;
}

/// Prove one loop's accesses and, on success, splice a guard block onto the
/// preheader edge and mark them `unchecked_access`.
/// Split a flattened address `k + sum(c_i * v_i)` (BYTES) into the pointer the
/// guard is placed on, plus an affine offset counted in elements of `width`.
///
/// The base pointer's coefficient is 1 BYTE - it is the object, not an index -
/// while every index term carries a multiple of `width`. So exactly one term
/// with coefficient 1 is the base, and everything else must be a whole number of
/// elements.
///
/// `bhSpanOffset` describes `c * iv + k + ds * d`: one induction term, a
/// constant, and at most ONE further varying value. That is a real limit, and it
/// is why `a[f * D + d]` with both `f` and `d` counting is not handled here (the
/// span coalescer covers it): two varying parts cannot be described. A zero
/// coefficient is still *kept* as that one value with `ds = 0` - it costs
/// nothing in the arithmetic, and dropping it would mean deciding by value
/// inspection which term "does not matter".
fn bhGroupFromLinForm(
    ctx: *const bhCtx,
    width: i64,
    lf: *const LinForm,
    out_base: *u16,
    out_off: *bhSpanOffset,
) bool {
    if (width <= 0 or lf.n == 0) return false;
    if (@rem(lf.k, width) != 0) return false;
    var off = bhSpanOffset{};
    var base: u16 = 0;
    var other: u16 = 0;
    var other_coeff: i64 = 0;
    var other_is_iv = false;
    var other2: u16 = 0;
    var other2_coeff: i64 = 0;
    for (lf.vs[0..lf.n], lf.cs[0..lf.n]) |v, c| {
        if (c == 1) {
            // The object itself.
            if (base != 0 or ctx.defs.cnt[v] == 0) return false;
            base = v;
            continue;
        }
        if (@rem(c, width) != 0) return false; // not a whole number of elements
        const scale = @divTrunc(c, width);
        if (v == ctx.iv) {
            if (other != 0) return false;
            other = v;
            other_coeff = scale;
            other_is_iv = true;
            continue;
        }
        if (!bhInvariant(ctx, v)) return false;
        if (other == 0) {
            other = v;
            other_coeff = scale;
            other_is_iv = false;
            continue;
        }
        // A second invariant value: `wd[f * D + d]` has two. Both are constant
        // over the proven loop, so the widest offset is still `iv = hi` with
        // them unchanged.
        if (other2 != 0) return false;
        other2 = v;
        other2_coeff = scale;
    }
    off.k = @divTrunc(lf.k, width);
    if (base == 0) return false;
    if (other != 0) {
        if (other_is_iv) {
            off.c = other_coeff;
        } else {
            off.d = other;
            off.ds = other_coeff;
        }
    }
    if (other2 != 0) {
        off.d2 = other2;
        off.d2s = other2_coeff;
    }
    if (off.c < 0 or off.ds < 0 or off.d2s < 0) return false;
    out_base.* = base;
    out_off.* = off;
    return true;
}

fn bhTryLoop(
    f: *IRFn,
    cfg: *const CFGInfo,
    defs: *const bhDefs,
    consts: *const bhConsts,
    st: *BoundsHoistStats,
    h: u16,
    back_src: u16,
) bool {
    if (h >= f.block_count or back_src >= f.block_count) return false;

    // ── 1. the natural loop ───────────────────────────────────────────────
    var in_loop: [MAX_BLOCKS_PER_FN]bool = @splat(false);
    var loop_blocks: [MAX_BLOCKS_PER_FN]u16 = undefined;
    var loop_n: usize = 0;
    in_loop[h] = true;
    loop_blocks[loop_n] = h;
    loop_n += 1;
    if (back_src != h) {
        var stack: [MAX_BLOCKS_PER_FN]u16 = undefined;
        var sp: usize = 0;
        in_loop[back_src] = true;
        loop_blocks[loop_n] = back_src;
        loop_n += 1;
        stack[sp] = back_src;
        sp += 1;
        while (sp > 0) {
            sp -= 1;
            const cur = stack[sp];
            for (0..cfg.pred_cnt[cur]) |pi| {
                const p = cfg.preds[cur][pi];
                if (p >= f.block_count or in_loop[p]) continue;
                if (loop_n >= loop_blocks.len or sp >= stack.len) return false;
                in_loop[p] = true;
                loop_blocks[loop_n] = p;
                loop_n += 1;
                stack[sp] = p;
                sp += 1;
            }
        }
    }

    var ctx = bhCtx{
        .f = f,
        .cfg = cfg,
        .defs = defs,
        .consts = consts,
        .in_loop = &in_loop,
        .h = h,
    };

    // ── 2. body op allowlist, access sites ────────────────────────────────
    const Site = struct { b: u16, i: u16 };
    var sites: [HOIST_MAX_SITES]Site = undefined;
    var site_n: usize = 0;
    for (loop_blocks[0..loop_n]) |bi| {
        const b = &f.blocks[bi];
        for (0..b.inst_count) |ii| {
            const op = b.insts[ii].op;
            if (bhAccessWidth(op) != 0 and bhAccessAddr(&b.insts[ii]) != 0) {
                // Already proven by an earlier round: not a site any more. This
                // is also what makes the pass terminate — a loop whose accesses
                // are all guarded has nothing left to hoist, so it is not
                // given a second (redundant) guard block on its entry edge.
                if (b.insts[ii].unchecked_access) continue;
                if (site_n >= sites.len) return false;
                sites[site_n] = .{ .b = bi, .i = @intCast(ii) };
                site_n += 1;
            } else if (!bhLoopOpAllowed(op)) {
                return false;
            }
        }
    }
    if (site_n == 0) return false;

    // A store that already runs unchecked was proven by somebody else (struct
    // parameter elision, or this pass in an earlier round) against a range this
    // guard does not describe. Refuse the loop rather than guard around a write
    // nobody bounded.
    for (loop_blocks[0..loop_n]) |bi| {
        const b = &f.blocks[bi];
        for (0..b.inst_count) |ii| {
            const inst = &b.insts[ii];
            if (!inst.unchecked_access) continue;
            if (inst.op == .deref_store or inst.op == .store_mem) return false;
        }
    }

    // ── 2b. exactly one way out, and it is the backedge test ──────────────
    // With a single exit the induction variable really does run up to `hi`, so
    // the widest offset of a proven group is genuinely touched on the last
    // iteration. That is what makes a trapping guard equivalent to the checked
    // program trapping: without it a loop could stop short of the range its
    // bound describes, and the guard would fault a run that never accessed out
    // of bounds. The body's op allowlist (no IO, no free, no return) means
    // nothing observable happens before that trap either.
    //
    // A successor that is a pure `unreachable_trap` block is not a control-flow
    // exit: it is a trap, exactly like the guard's own trap. The frontend
    // emits such a block for the pointer-indexing wraparound guard
    // (`idx + (1<<59) < (1<<60)`), which traps when the index would overflow
    // 64 bits. That trap is a subset of the guard's trap conditions: if the
    // index wraps, the address `base + idx*8` overflows and cannot lie inside
    // a live chunk, so the guard would fault too. The trap therefore does not
    // let the loop "stop short" — it either runs to completion or faults, and
    // the guard faults in every case the trap would. Skipping it when counting
    // exits lets the ordinary `while`-loop shape (whose header carries that
    // guard) be hoisted while preserving the single-real-exit invariant.
    {
        var exits: usize = 0;
        for (loop_blocks[0..loop_n]) |bi| {
            var succs: [2]u16 = .{ 0, 0 };
            const ns = getSuccs(&f.blocks[bi], &succs);
            for (succs[0..ns]) |s| {
                if (s >= f.block_count or in_loop[s]) continue;
                if (bhIsTrapBlock(f, s)) continue; // a trap, not an exit
                exits += 1;
                if (bi != back_src) return false;
            }
        }
        if (exits != 1) return false;
    }

    // ── 3. the only way in is one preheader that dominates the header ─────
    var pre: i32 = -1;
    for (loop_blocks[0..loop_n]) |bi| {
        for (0..cfg.pred_cnt[bi]) |pi| {
            const p = cfg.preds[bi][pi];
            if (p >= f.block_count or in_loop[p]) continue;
            if (bi != h) return false; // an entry that is not the header
            if (pre == -1) {
                pre = @intCast(p);
            } else if (pre != @as(i32, @intCast(p))) {
                return false; // two distinct preheaders: no single guard site
            }
        }
    }
    if (pre < 0) return false;
    const pre_b: u16 = @intCast(pre);
    if (!dominates(cfg, pre_b, h)) return false;
    const pblk = &f.blocks[pre_b];
    if (pblk.inst_count == 0) return false;

    // ── 4. canonical induction variable, from the backedge test ───────────
    const bb = &f.blocks[back_src];
    if (bb.inst_count == 0) return false;
    const bterm = bb.insts[bb.inst_count - 1];
    if (bterm.op != .cond_jump) return false;
    if (bterm.target_block != h) return false; // the backedge is the "continue" edge
    var iv: u16 = 0;
    var hi_val: bhSpanValue = .{};
    var hi_adj: i64 = 0; // -1 when the bound is exclusive (`<`)
    {
        const cv = bterm.src1;
        if (cv == 0 or cv >= MAX_TRACKED_VREGS or defs.cnt[cv] != 1) return false;
        if (defs.blk[cv] >= f.block_count) return false;
        const ci = f.blocks[defs.blk[cv]].insts[defs.idx[cv]];
        var left: u16 = 0;
        var right: u16 = 0;
        var incl = false;
        switch (ci.op) {
            .cmp_le => {
                left = ci.src1;
                right = ci.src2;
                incl = true;
            },
            .cmp_lt => {
                left = ci.src1;
                right = ci.src2;
            },
            .cmp_ge => {
                left = ci.src2;
                right = ci.src1;
                incl = true;
            },
            .cmp_gt => {
                left = ci.src2;
                right = ci.src1;
            },
            else => return false,
        }
        if (!incl) hi_adj = -1;
        iv = left;
        if (iv == 0 or iv >= MAX_TRACKED_VREGS) return false;
        // The bound: a constant, or one vreg with a single definition. A bound
        // that is redefined anywhere could differ between the entry test and
        // the guard, which would invalidate `lo <= hi`.
        if (right > 0 and right < MAX_TRACKED_VREGS and consts.known[right]) {
            hi_val = .{ .val = consts.val[right] };
        } else {
            if (!bhStable(&ctx, right)) return false;
            hi_val = .{ .v = right };
        }
        if (right == iv) return false;
    }
    ctx.iv = iv;

    // ── 5. exactly two definitions of `iv`: init outside, increment at the
    //       bottom of the backedge block ──────────────────────────────────
    var init_at: i32 = -1; // index in the defining block, -1 = none
    var init_blk: u16 = 0;
    var inc_at: i32 = -1;
    var inc_blk: u16 = 0;
    for (0..f.block_count) |bi| {
        const b = &f.blocks[bi];
        for (0..b.inst_count) |ii| {
            if (b.insts[ii].dest != iv) continue;
            if (in_loop[@intCast(bi)]) {
                if (inc_at >= 0) return false;
                inc_at = @intCast(ii);
                inc_blk = @intCast(bi);
            } else {
                if (init_at >= 0) return false;
                init_at = @intCast(ii);
                init_blk = @intCast(bi);
            }
        }
    }
    if (init_at < 0 or inc_at < 0) return false;
    if (inc_blk != back_src) return false; // the increment must close the iteration
    if (!dominates(cfg, init_blk, h)) return false;
    const inc_idx: u16 = @intCast(inc_at);
    const init_idx: u16 = @intCast(init_at);

    // The step must be a positive constant, and nothing in the backedge block
    // may touch memory after it: an access there would see an `iv` that has
    // already left the proven range.
    var step: i64 = 0;
    {
        const inc = f.blocks[inc_blk].insts[inc_idx];
        if (inc.op == .add) {
            if (inc.src1 == iv) {
                if (!constOfOperand(consts, inc.src2, &step)) return false;
            } else if (inc.src2 == iv) {
                if (!constOfOperand(consts, inc.src1, &step)) return false;
            } else return false;
        } else if (inc.op == .copy) {
            // rotated form: `t = iv + step; iv = copy t`
            const t = inc.src1;
            if (t == 0 or t >= MAX_TRACKED_VREGS or defs.cnt[t] != 1) return false;
            if (defs.blk[t] != inc_blk or defs.idx[t] >= inc_idx) return false;
            const ti = f.blocks[defs.blk[t]].insts[defs.idx[t]];
            if (ti.op != .add) return false;
            if (ti.src1 == iv) {
                if (!constOfOperand(consts, ti.src2, &step)) return false;
            } else if (ti.src2 == iv) {
                if (!constOfOperand(consts, ti.src1, &step)) return false;
            } else return false;
        } else return false;
        if (step <= 0) return false; // only a growing `iv` has lo as its minimum
        for (sites[0..site_n]) |s| {
            if (s.b != inc_blk) continue;
            if (s.i > inc_idx) return false;
        }
    }

    // `lo` as a constant, when the init proves one (used for the trip-count
    // test and to fold the span). At runtime the guard block reads `iv` itself,
    // which still holds `lo` on the edge into the loop.
    var lo_const: ?i64 = null;
    {
        const init = f.blocks[init_blk].insts[init_idx];
        switch (init.op) {
            .const_int => lo_const = init.imm,
            .copy => {
                const s = init.src1;
                if (s > 0 and s < MAX_TRACKED_VREGS and consts.known[s]) lo_const = consts.val[s];
            },
            else => {},
        }
    }
    // On the edge into the loop `iv` still holds its initial value, so the
    // guard block can read it directly. When the init proves a constant,
    // folding it in keeps the whole span arithmetic constant, which shrinks
    // the guard block to a couple of instructions and lets the backends emit
    // the length as an immediate.
    const lo_val = if (lo_const) |lc| bhSpanValue{ .val = lc } else bhSpanValue{ .v = iv };

    // ── 6. the entry edge must guarantee lo <= hi ─────────────────────────
    {
        const pterm = pblk.insts[pblk.inst_count - 1];
        var unconditional = false;
        switch (pterm.op) {
            .jump => {
                if (pterm.target_block != h) return false;
                unconditional = true;
            },
            .cond_jump => {
                if (pterm.target_block != h) return false;
                if (pterm.alt_block == h) {
                    unconditional = true; // both edges enter: the test proves nothing
                } else {
                    const pcv = pterm.src1;
                    if (pcv == 0 or pcv >= MAX_TRACKED_VREGS or defs.cnt[pcv] != 1) return false;
                    if (defs.blk[pcv] != pre_b) return false;
                    const pi = f.blocks[defs.blk[pcv]].insts[defs.idx[pcv]];
                    var left: u16 = 0;
                    var right: u16 = 0;
                    switch (pi.op) {
                        .cmp_le => {
                            left = pi.src1;
                            right = pi.src2;
                            if (hi_adj != 0) return false;
                        },
                        .cmp_lt => {
                            left = pi.src1;
                            right = pi.src2;
                            if (hi_adj == 0) return false;
                        },
                        .cmp_ge => {
                            left = pi.src2;
                            right = pi.src1;
                            if (hi_adj != 0) return false;
                        },
                        .cmp_gt => {
                            left = pi.src2;
                            right = pi.src1;
                            if (hi_adj == 0) return false;
                        },
                        else => return false,
                    }
                    if (left != iv) return false;
                    // same bound value as the backedge test
                    if (hi_val.v == 0) {
                        if (!(right > 0 and right < MAX_TRACKED_VREGS and consts.known[right] and
                            consts.val[right] == hi_val.val)) return false;
                    } else if (right != hi_val.v) return false;
                }
            },
            else => return false,
        }
        if (unconditional) {
            // Nothing tests the range, so it has to be a constant fact.
            if (lo_const == null or hi_val.v != 0) return false;
            const hi_eff = @addWithOverflow(hi_val.val, hi_adj);
            if (hi_eff[1] != 0) return false;
            if (lo_const.? > hi_eff[0]) return false;
        }
    }

    // ── 7. offsets: group the accesses by (base, offset expression) ───────
    // An access whose address cannot be bounded is simply left out of every
    // group and keeps its own per-access check; only what is proven gets
    // hoisted. A group is usable only if one of its accesses sits in the
    // header, which — with the single exit above — is the access that touches
    // the group's widest offset on the loop's last iteration.
    var lin_consts: SpanConsts = .{};
    spanBuildConsts(f, &lin_consts);
    // hoisted. A group is usable only if an access is guaranteed to execute on
    // the final iteration: either in the header (rotated form) or in the
    // backedge block before its exit test.
    //
    // Safety of `reaches_last` (why "executes on the final iteration" makes the
    // guard equivalent to the checked program):
    //   • Step 2b gives the loop exactly one real exit — the backedge test.
    //     Trap blocks are excluded from the count, so the loop either runs
    //     every iteration up to the test that finally fails, or it faults; it
    //     cannot stop short of the range its bound describes.
    //   • An access in the backedge block is positioned before that exit test,
    //     so on the final (test-failing) iteration control reaches the access
    //     before branching out — the widest-offset access really runs.
    //   • An access in the header runs on every iteration: the header is the
    //     natural-loop entry, reached from the preheader (first iteration) and
    //     from the backedge (later ones), and a block's non-terminator
    //     instructions execute unconditionally when the block is reached. So
    //     the header access runs on the final iteration too.
    //   • The guard's span is `[c*lo + k, c*hi + k + width]`, whose endpoints
    //     are exactly the first (iv = lo) and last (iv = hi) touched offsets.
    //     Both endpoints are touched (first iteration runs because step 6
    //     proves lo <= hi; last iteration runs by the two lemmas above). Hence
    //     if the guard faults, the corresponding endpoint access is out of
    //     bounds and the checked program would fault on it; if the guard
    //     passes, every touched address lies inside the validated chunk. The
    //     hoisted guard is therefore equivalent to the per-access checks.
    const Group = struct { base: u16, off: bhSpanOffset, width: i64, reaches_last: bool };
    var groups: [HOIST_MAX_GROUPS]Group = undefined;
    var group_n: usize = 0;
    var site_group: [HOIST_MAX_SITES]i32 = @splat(-1);
    for (sites[0..site_n], 0..) |s, si| {
        ctx.site = s.b;
        const inst = f.blocks[s.b].insts[s.i];
        const width = bhAccessWidth(inst.op);
        const addr = bhAccessAddr(&inst);
        if (addr == 0 or addr >= MAX_TRACKED_VREGS) continue;
        var base: u16 = 0;
        var off: bhSpanOffset = .{};
        var got = false;
        if (defs.cnt[addr] == 1 and defs.blk[addr] == s.b and in_loop[s.b] and
            defs.idx[addr] < s.i)
        {
            const pa = f.blocks[defs.blk[addr]].insts[defs.idx[addr]];
            if (pa.op == .call_ptr_add and pa.arg_count >= 2) {
                base = pa.args[0];
                got = bhAnalyzeOffset(&ctx, pa.args[1], 0, &off);
            } else {
                // No `@ptr_add` to read: lowering folds the byte offset into the
                // address itself - `a + idx * width`, or `a + (idx << 3)` after
                // strength reduction. Flatten the whole address with the same
                // linear form the span coalescer uses, then split it into the
                // base pointer and an affine offset in elements.
                var lf = LinForm{};
                const form_ok = spanFormOfAt(&f.blocks[s.b], &lin_consts, addr, s.i, &lf, 1, 0);
                if (form_ok) got = bhGroupFromLinForm(&ctx, width, &lf, &base, &off);
            }
            const addr_base: u16 = switch (pa.op) {
                .call_ptr_add => if (pa.arg_count >= 2) pa.args[0] else continue,
                .add => pa.src1,
                else => continue,
            };
            const addr_off: u16 = switch (pa.op) {
                .call_ptr_add => pa.args[1],
                .add => pa.src2,
                else => unreachable,
            };
            base = addr_base;
            // The direct affine proof is authoritative for the byte offset;
            // don't leave `got` tied to the flattened-form attempt above.
            got = bhAnalyzeOffset(&ctx, addr_off, 0, &off);
            if (!got) continue;
        } else {
            base = addr; // the access address is the invariant pointer itself
            got = bhInvariant(&ctx, base);
        }
        if (!got) continue;
        if (base == iv or !bhInvariant(&ctx, base)) continue;
        if (off.d != 0 and (off.d == iv or !bhInvariant(&ctx, off.d))) continue;
        if (off.d2 != 0 and (off.d2 == iv or !bhInvariant(&ctx, off.d2))) continue;
        if (off.c < 0) continue;

        var gi: usize = group_n;
        var found = false;
        for (0..group_n) |g| {
            if (groups[g].base == base and groups[g].off.c == off.c and
                groups[g].off.k == off.k and groups[g].off.d == off.d and
                groups[g].off.ds == off.ds and groups[g].off.d2 == off.d2 and
                groups[g].off.d2s == off.d2s)
            {
                gi = g;
                found = true;
                break;
            }
        }
        if (!found) {
            if (group_n >= groups.len) continue; // too many families: leave it checked
            groups[group_n] = .{ .base = base, .off = off, .width = width, .reaches_last = s.b == h or s.b == back_src };
            gi = group_n;
            group_n += 1;
        } else {
            if (width > groups[gi].width) groups[gi].width = width;
            if (s.b == h or s.b == back_src) groups[gi].reaches_last = true;
        }
        site_group[si] = @intCast(gi);
    }
    // Drop the groups that never reach the header, and unmark their sites.
    {
        var w: usize = 0;
        var remap: [HOIST_MAX_GROUPS]i32 = @splat(-1);
        for (0..group_n) |g| {
            if (!groups[g].reaches_last) continue;
            remap[g] = @intCast(w);
            groups[w] = groups[g];
            w += 1;
        }
        group_n = w;
        for (site_group[0..site_n], 0..) |sg, si| {
            if (sg < 0) continue;
            site_group[si] = remap[@intCast(sg)];
        }
    }
    if (group_n == 0) return false;

    // ── 8. what the guard costs has to be earned back ─────────────────────
    // One verifier call replaces `trips` inline chunk-cache probes, so a short
    // provable trip count does not pay for a guard on its own edge. It can
    // still pay if the guard moves out to an enclosing loop (step 9b), where it
    // runs once per outer entry instead of once per inner entry.
    var hi_eff_const: ?i64 = null;
    if (hi_val.v == 0) {
        const r = @addWithOverflow(hi_val.val, hi_adj);
        if (r[1] != 0) return false;
        hi_eff_const = r[0];
    }
    var trips_ok = true;
    if (lo_const != null and hi_eff_const != null) {
        if (lo_const.? > hi_eff_const.?) return false; // the loop never runs
        const span_iv = @subWithOverflow(hi_eff_const.?, lo_const.?);
        if (span_iv[1] != 0) return false;
        // Both operands are non-negative here (lo <= hi, step > 0).
        const trips = @divTrunc(span_iv[0], step) + 1;
        trips_ok = trips >= HOIST_MIN_TRIPS;
    }

    // ── 9. build the guard block ──────────────────────────────────────────
    var nb: [HOIST_MAX_NB_INSTS]IRInst = undefined;
    var nb_n: usize = 0;
    var next_v: u32 = f.vreg_count;

    for (groups[0..group_n]) |g| {
        // start = base + c*lo + k + ds*d
        var t: ?bhSpanValue = bhSpanValue{ .val = 0 };
        if (g.off.c != 0) {
            t = bhNbChecked(&nb, &nb_n, &next_v, .call_checked_mul, .{ .val = g.off.c }, lo_val) orelse return false;
        }
        if (g.off.k != 0) {
            t = bhNbChecked(&nb, &nb_n, &next_v, .call_checked_add, t.?, .{ .val = g.off.k }) orelse return false;
        }
        const var_terms = [_]struct { v: u16, s: i64 }{
            .{ .v = g.off.d, .s = g.off.ds },
            .{ .v = g.off.d2, .s = g.off.d2s },
        };
        for (var_terms) |term| {
            if (term.v == 0) continue;
            const dv = bhSpanValue{ .v = term.v };
            if (term.s == 1) {
                t = bhNbChecked(&nb, &nb_n, &next_v, .call_checked_add, t.?, dv) orelse return false;
            } else {
                const scaled = bhNbChecked(&nb, &nb_n, &next_v, .call_checked_mul, .{ .val = term.s }, dv) orelse return false;
                t = bhNbChecked(&nb, &nb_n, &next_v, .call_checked_add, t.?, scaled) orelse return false;
            }
        }
        var addr_v: u16 = g.base;
        if (!(t.?.v == 0 and t.?.val == 0)) {
            const off_v = bhNbValue(&nb, &nb_n, &next_v, t.?) orelse return false;
            const av = bhNbFresh(&next_v);
            if (av == 0) return false;
            if (!bhNbPush(&nb, &nb_n, .{
                .op = .call_ptr_add,
                .dest = av,
                .args = .{ g.base, off_v, 0, 0, 0, 0, 0, 0 },
                .arg_count = 2,
            })) return false;
            addr_v = av;
        }

        // len = c*(hi - lo) + width   (k and ds*d cancel out)
        var len: bhSpanValue = .{ .val = g.width };
        if (g.off.c != 0) {
            var diff = bhNbChecked(&nb, &nb_n, &next_v, .call_checked_sub, hi_val, lo_val) orelse return false;
            if (hi_adj != 0) {
                diff = bhNbChecked(&nb, &nb_n, &next_v, .call_checked_add, diff, .{ .val = hi_adj }) orelse return false;
            }
            const prod = bhNbChecked(&nb, &nb_n, &next_v, .call_checked_mul, .{ .val = g.off.c }, diff) orelse return false;
            len = bhNbChecked(&nb, &nb_n, &next_v, .call_checked_add, prod, .{ .val = g.width }) orelse return false;
        }
        if (len.v == 0 and len.val <= 0) return false; // never a zero-length proof

        if (len.v == 0) {
            if (!bhNbPush(&nb, &nb_n, .{
                .op = .bounds_hoist_guard,
                .args = .{ addr_v, 0, 0, 0, 0, 0, 0, 0 },
                .arg_count = 1,
                .imm = len.val,
            })) return false;
        } else {
            if (!bhNbPush(&nb, &nb_n, .{
                .op = .bounds_hoist_guard,
                .args = .{ addr_v, len.v, 0, 0, 0, 0, 0, 0 },
                .arg_count = 2,
            })) return false;
        }
    }

    // ── 9b. move the guard outward while the span stays invariant ─────────
    // The guard proves a property of a chunk, and the body allowlist means
    // nothing inside the loop can invalidate one. So when every value the guard
    // reads is also invariant in an enclosing loop, and that loop's body is held
    // to the same allowlist, the very same guard can sit on the enclosing loop's
    // entry edge instead: it then runs once per entry into the outer loop rather
    // than once per entry into this one. That is what makes a short inner loop
    // worth hoisting at all — a k-means centroid scan of 8 iterations over an
    // 8-element buffer becomes one guard per Lloyd iteration instead of one per
    // point, and its 16 probes per point disappear.
    var ins_h: u16 = h;
    var ins_pre: u16 = pre_b;
    if (bhEntryAlwaysTaken(f, defs, consts, pre_b, h, iv, lo_const)) {
        var cur: [MAX_BLOCKS_PER_FN]bool = undefined;
        @memcpy(cur[0..f.block_count], in_loop[0..f.block_count]);
        // The block an enclosing header has to fall through to, unconditionally,
        // for the inner loop's accesses to be certain to run.
        var reach: u16 = pre_b;
        const vreg_floor: u16 = f.vreg_count; // everything above is local to nb
        for (0..4) |_| {
            var enc: bhEnclosing = .{};
            if (!bhFindEnclosing(f, cfg, &cur, &enc)) break;
            if (!bhCanRelocate(f, cfg, defs, consts, &enc, nb[0..nb_n], vreg_floor, reach)) break;
            @memcpy(cur[0..f.block_count], enc.in_set[0..f.block_count]);
            reach = enc.header;
            ins_h = enc.header;
            ins_pre = enc.pre;
            trips_ok = true; // once per outer entry now, not once per inner entry
        }
    }
    if (!trips_ok) return false;
    if (ins_pre >= ins_h) return false;
    if (next_v + 2 >= MAX_TRACKED_VREGS) return false;
    if (f.block_count + 1 >= MAX_BLOCKS_PER_FN) return false;
    // The guard block is spliced in *at* `ins_h`, so its jump to the block that
    // follows it (ins_h + 1 after the shift) is a forward edge.
    if (!bhNbPush(&nb, &nb_n, .{ .op = .jump, .target_block = ins_h + 1 })) return false;

    // ── 10. commit: splice the block in, redirect the edge, uncheck the
    //        proven accesses ──────────────────────────────────────────────
    // Placement matters for code quality, not just correctness. Appending the
    // guard block at the end of the block array made its jump to the header a
    // long *backward* edge, and the codegen detects loops with a backward-edge
    // heuristic (analyzeElidedConsts and friends mark every block in
    // [target..source] as "inside a loop"). One guard block at the end therefore
    // marked most of the function as a loop body, which pinned far more
    // constants into the five callee-saved registers and cost hot loops their
    // registers — measured as n-body running 13% slower with a byte-identical
    // hot loop. Inserted directly before its header the guard's jump is forward,
    // the real backedge is untouched, and every heuristic sees exactly the loops
    // it saw before.
    var shift: u32 = f.block_count;
    while (shift > ins_h) : (shift -= 1) f.blocks[shift] = f.blocks[shift - 1];
    f.block_count += 1;
    f.vreg_count = @intCast(next_v); // checked against MAX_TRACKED_VREGS above

    // Every reference to a block at or after the insertion point moves up by
    // one. The guard slot itself is skipped and filled in below.
    for (0..f.block_count) |bi| {
        f.blocks[bi].label = @intCast(bi);
        if (bi == ins_h) continue;
        for (0..f.blocks[bi].inst_count) |ii| {
            const inst = &f.blocks[bi].insts[ii];
            switch (inst.op) {
                .jump, .cond_jump => {
                    if (inst.target_block >= ins_h) inst.target_block += 1;
                    if (inst.op == .cond_jump and inst.alt_block >= ins_h) inst.alt_block += 1;
                },
                .phi => {
                    for (0..@min(inst.arg_count, inst.phi_blocks.len)) |pi| {
                        if (inst.phi_blocks[pi] >= ins_h) inst.phi_blocks[pi] += 1;
                    }
                },
                else => {},
            }
        }
    }

    f.blocks[ins_h].label = ins_h;
    f.blocks[ins_h].inst_count = @intCast(nb_n);
    for (0..nb_n) |i| f.blocks[ins_h].insts[i] = nb[i];

    // The preheader kept its index (ins_pre < ins_h); its edge to the old header
    // now points at ins_h + 1 and is redirected through the guard block.
    const pt = &f.blocks[ins_pre].insts[f.blocks[ins_pre].inst_count - 1];
    if (pt.target_block == ins_h + 1) pt.target_block = ins_h;
    if (pt.op == .cond_jump and pt.alt_block == ins_h + 1) pt.alt_block = ins_h;

    for (sites[0..site_n], 0..) |s, si| {
        // Only the accesses a guard actually covers lose their own check;
        // everything unproven stays exactly as safe as it was.
        if (site_group[si] < 0) continue;
        const sb: u16 = if (s.b >= ins_h) s.b + 1 else s.b;
        f.blocks[sb].insts[s.i].unchecked_access = true;
        st.accesses_rewritten += 1;
    }
    st.loops_hoisted += 1;
    return true;
}

fn constOfOperand(consts: *const bhConsts, v: u16, out: *i64) bool {
    if (v == 0 or v >= MAX_TRACKED_VREGS) return false;
    if (!consts.known[v]) return false;
    out.* = consts.val[v];
    return true;
}

fn hoistBoundsChecksFn(f: *IRFn, st: *BoundsHoistStats) bool {
    if (f.block_count < 2) return false;
    var defs: bhDefs = .{};
    var consts: bhConsts = .{};
    var changed = false;
    // Each success splices a block in, which invalidates the CFG facts, so the
    // scan restarts. The cap bounds the work; loops that stay unprovable are
    // simply left fully checked.
    var round: u32 = 0;
    while (round < 8) : (round += 1) {
        var cfg: CFGInfo = .{};
        buildCFGInfo(f, &cfg);
        if (cfg.pred_overflow or cfg.rpo_len == 0) break;
        bhBuildDefs(f, &defs);
        bhBuildConsts(f, &cfg, &defs, &consts);
        if (!bhTryOnce(f, &cfg, &defs, &consts, st)) break;
        changed = true;
    }
    return changed;
}

fn bhTryOnce(
    f: *IRFn,
    cfg: *const CFGInfo,
    defs: *const bhDefs,
    consts: *const bhConsts,
    st: *BoundsHoistStats,
) bool {
    for (0..f.block_count) |bi| {
        var succs: [2]u16 = .{ 0, 0 };
        const ns = getSuccs(&f.blocks[bi], &succs);
        for (succs[0..ns]) |hs| {
            if (hs >= f.block_count) continue;
            // A backedge: the target dominates the source, so it is a loop
            // header and `bi` closes one iteration.
            if (!dominates(cfg, hs, @intCast(bi))) continue;
            st.loops_considered += 1;
            if (bhTryLoop(f, cfg, defs, consts, st, hs, @intCast(bi))) return true;
        }
    }
    return false;
}

pub fn hoistBoundsChecks(module: *IRModule, stats: ?*BoundsHoistStats) bool {
    var local = BoundsHoistStats{};
    var changed = false;
    for (0..module.fn_count) |fi| {
        if (hoistBoundsChecksFn(&module.fns[fi], &local)) changed = true;
    }
    if (stats) |s| {
        s.* = local;
    }
    return changed;
}

// ════════════════════════════════════════════════════════════════════════════
// PROVABLY-LOCAL STRUCT BLOCKS
// ════════════════════════════════════════════════════════════════════════════
// `S { ... }` lowers to `call_malloc(sd.total_size)` plus one `field_store` per
// field, and nothing in the language ever frees that block: a struct value is
// an immutable aggregate with no destructor and no user-visible handle to
// release. So each *execution* of a struct literal costs one block that stays
// allocated for the life of the process.
//
// Measured with ai/noema_v3/perf/mem_bisect.lir and a standalone probe
// (200k iterations, peak RSS of a single child process):
//
//    3-field struct literal in the loop    11.5 B/iteration
//    7-field struct literal in the loop    75.8 B/iteration
//   17-field struct literal in the loop   204.3 B/iteration
//   control, no struct literal              0.07 B/iteration
//   same struct built once outside it       0.42 B/iteration
//
// In the NoemaV3 training path this is the whole of the observed growth: the
// backward pass builds Nv3LinearGrad/Nv3SwiGluBuf/Nv3SwiGluGrad per corpus row
// and Nv3LevelSpec/Nv3HierBwdCtx/Nv3HaibSeq per level, which retained
// 0.26 MB per `nv3_ek_hnb_top_fwd_bwd` call and 0.62 MB per full step, while
// the allocation-only probes (76 slots, 11 sizes, 400 rounds) stayed flat.
//
// The uses of a struct value are exactly: reading its fields, writing them
// during construction, naming it again (`copy`/`phi`), deriving a pointer from
// it (`@ptr_add`), and passing it by value — the callee receives the block
// address. This pass releases the block right after its last use, but only
// where the block provably cannot be reachable afterwards:
//
//   * every use of the value and of every alias of it sits in the block that
//     allocated it, so the free executes exactly once per allocation (this is
//     what makes it safe inside a loop body);
//   * no use returns it, stores it into memory or into another aggregate, takes
//     a pointer to it, or hands it to an indirect/unknown call;
//   * every function it is passed to is proven not to retain any argument —
//     `fnRetainsArgs` below, a fixed point over the call graph seeded from the
//     parameter slots and grown through copy/phi/ptr_add aliases.
//
// Releasing a dead block cannot change any computed value, so results stay
// bit-identical; a mistaken proof would instead be caught immediately by the
// runtime's freed-chunk cookie (use-after-free trap), which the test suite
// exercises on all four backends.
//
// Only `call_malloc` carrying IRGen's `struct_alloc` marker is considered.
// User `@malloc`, array/tuple literals and closures keep their existing
// ownership rules and are never touched here.

const STRUCT_ALIAS_MAX_VREGS = 16384;
const AliasWords = STRUCT_ALIAS_MAX_VREGS / 64;
const AliasBits = [AliasWords]u64;

fn aliasHas(a: *const AliasBits, v: u16) bool {
    if (v == 0 or v >= STRUCT_ALIAS_MAX_VREGS) return false;
    return (a[v >> 6] & (@as(u64, 1) << @intCast(v & 63))) != 0;
}

fn aliasPut(a: *AliasBits, v: u16) void {
    if (v == 0 or v >= STRUCT_ALIAS_MAX_VREGS) return;
    a[v >> 6] |= (@as(u64, 1) << @intCast(v & 63));
}

fn aliasEmpty(a: *const AliasBits) bool {
    for (a) |w| if (w != 0) return false;
    return true;
}

fn instTouchesAlias(inst: *const IRInst, a: *const AliasBits) bool {
    if (aliasHas(a, inst.dest)) return true;
    if (aliasHas(a, inst.src1)) return true;
    if (aliasHas(a, inst.src2)) return true;
    var k: u8 = 0;
    while (k < inst.arg_count) : (k += 1) {
        if (aliasHas(a, inst.args[k])) return true;
    }
    return false;
}

fn anyArgAlias(inst: *const IRInst, a: *const AliasBits) bool {
    var k: u8 = 0;
    while (k < inst.arg_count) : (k += 1) {
        if (aliasHas(a, inst.args[k])) return true;
    }
    return false;
}

/// Grow `a` through the operations that produce another name for the same
/// block rather than a new value: `copy`, `phi` and `@ptr_add`.
fn growAliases(f: *const IRFn, a: *AliasBits) void {
    // Slot flow: `var s = <literal>` parks the block pointer in a local slot
    // and later `load_local`s reload the SAME block under fresh vregs. The
    // taint bitmap is monotone; a slot reused by an unrelated variable only
    // over-approximates, which disqualifies more frees, never fewer.
    var taint: SlotTaintBits = @splat(0);
    var iter: u32 = 0;
    while (iter < 32) : (iter += 1) {
        var changed = false;
        var bi: u32 = 0;
        while (bi < f.block_count) : (bi += 1) {
            const b = &f.blocks[bi];
            var i: usize = 0;
            while (i < b.inst_count) : (i += 1) {
                const inst = &b.insts[i];
                var from: u16 = 0;
                switch (inst.op) {
                    .copy => if (aliasHas(a, inst.src1)) {
                        from = inst.dest;
                    },
                    .call_ptr_add => if (inst.arg_count >= 1 and aliasHas(a, inst.args[0])) {
                        from = inst.dest;
                    },
                    .phi => {
                        var k: u8 = 0;
                        while (k < inst.arg_count) : (k += 1) {
                            if (aliasHas(a, inst.args[k])) {
                                from = inst.dest;
                                break;
                            }
                        }
                    },
                    .store_local => if (aliasHas(a, inst.src1) and !slotTainted(&taint, inst.slot)) {
                        slotTaint(&taint, inst.slot);
                        changed = true;
                    },
                    .load_local => if (inst.slot != 0 and slotTainted(&taint, inst.slot)) {
                        from = inst.dest;
                    },
                    else => {},
                }
                if (from != 0 and !aliasHas(a, from)) {
                    aliasPut(a, from);
                    changed = true;
                }
            }
        }
        if (!changed) return;
    }
}

/// Slots whose address is taken anywhere in `f` (addr_of/alloca). A value
/// parked in such a slot can leave the frame through the address, which the
/// vreg-based alias scan cannot see.
fn collectAddrTakenSlots(f: *const IRFn, addr_taken: *SlotTaintBits) void {
    var bi: u32 = 0;
    while (bi < f.block_count) : (bi += 1) {
        const b = &f.blocks[bi];
        var i: usize = 0;
        while (i < b.inst_count) : (i += 1) {
            const op = b.insts[i].op;
            if (op == .addr_of or op == .alloca) slotTaint(addr_taken, b.insts[i].slot);
        }
    }
}

/// Ops that consume a value without ever making its address reachable
/// elsewhere: constants, scalar arithmetic and comparison, width/float
/// conversions, control flow, naming a value again, and reading *through* a
/// pointer. The IR is untyped, so a parameter alias set also contains plain
/// i64/f64 parameters, and those are consumed by exactly these ops in almost
/// every function (`while i < n`, `n as f64`). Treating such a use as
/// publication would mark nearly every callee as retaining and disable the
/// release for the structs passed to it, which is what an earlier version of
/// this pass did: the standalone struct probe went flat while the training path
/// kept its 0.26 MB per backward call.
///
/// Anything not listed here — every store, `ret`, and every `call_*` builtin —
/// still counts as publication, because a builtin could stash the address.
fn isScalarUseOp(op: IROp) bool {
    return switch (op) {
        .const_int,
        .const_str,
        .copy,
        .phi,
        .load_local,
        .alloca,
        .add,
        .sub,
        .mul,
        .div,
        .udiv,
        .mod,
        .umod,
        .shl,
        .shr,
        .ushr,
        .fadd,
        .fsub,
        .fmul,
        .fdiv,
        .fneg,
        .fcmp_eq,
        .fcmp_ne,
        .fcmp_lt,
        .fcmp_le,
        .fcmp_gt,
        .fcmp_ge,
        .itof,
        .uitof,
        .ftoi,
        .ftou,
        .f32_to_f64,
        .f64_to_f32,
        .sext8,
        .sext16,
        .sext32,
        .zext8,
        .zext16,
        .zext32,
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
        .bit_and,
        .bit_or,
        .bit_xor,
        .bit_not,
        .neg,
        .logic_not,
        .logic_and,
        .logic_or,
        .ternary,
        .select,
        .jump,
        .cond_jump,
        .unreachable_trap,
        .call_ptr_add,
        .field_access,
        .load_mem,
        => true,
        else => false,
    };
}

/// Slot-taint bitmaps for fnRetainsArgs. `inst.slot` is u16, so 65536 bits
/// (8 KiB) cover every slot a function can name; no conservative cutoff is
/// needed for in-range slots.
const SlotTaintWords = 1024;
const SlotTaintBits = [SlotTaintWords]u64;

fn slotTainted(t: *const SlotTaintBits, s: u16) bool {
    return (t[s >> 6] & (@as(u64, 1) << @intCast(s & 63))) != 0;
}

fn slotTaint(t: *SlotTaintBits, s: u16) void {
    t[s >> 6] |= (@as(u64, 1) << @intCast(s & 63));
}

fn whyRetainsEnabled() bool {
    return (util.getEnv("LIR_OPTDBG_WHY") != null);
}

fn whyRet(fi: u32, reason: []const u8, op: []const u8, callee: i32, slot: i64) void {
    if (whyRetainsEnabled()) std.debug.print("WHY[{d}] {s} op={s} callee={d} slot={d}\n", .{ fi, reason, op, callee, slot });
}

fn whyRetInst(fi: u32, reason: []const u8, bi: u32, i: usize, inst: *const ir.IRInst) void {
    if (whyRetainsEnabled()) std.debug.print("WHY[{d}] {s} op={s} b={d} i={d} dest={d} src1={d} src2={d} callee={d} slot={d} off={d}\n", .{ fi, reason, @tagName(inst.op), bi, i, inst.dest, inst.src1, inst.src2, inst.callee_fn_idx, inst.slot, inst.field_offset });
}

/// Builtin ops that may PARK the passed pointer/value inside a structure that
/// outlives the call, or DESTROY it. Everything else in the builtin family
/// copies or reads the content (file I/O, byte reads, string ops, hashing,
/// memcpy/memset, checked arithmetic, printing) without retaining the pointer
/// itself; the previous rule treated every builtin missing from a small
/// scalar allowlist as retention, which flagged the corpus-loading read paths
/// of nearly every kernel callee.
fn isParkingBuiltin(op: ir.IROp) bool {
    return switch (op) {
        .call_map_set,
        .call_map_get,
        .call_map_del,
        .call_map_free,
        .call_array_push,
        .call_array_set,
        .call_array_free,
        .call_chan_send,
        .call_atomic_add,
        .call_atomic_cas,
        .call_free,
        => true,
        else => false,
    };
}

/// True when a value derived from one of `f`'s parameters can outlive the call:
/// it is returned, written as a VALUE into memory or into another aggregate,
/// published through the address of a slot it was parked in, destroyed, or
/// handed to a call that itself retains arguments.
///
/// Three conservatisms of the previous rule made it useless on the NOEMA
/// training kernels (measured: 41 of 54 struct-allocating functions were
/// "retaining", ~2.5 KB heap growth per 32-row training step, RSS and
/// per-step wall growing linearly over long runs):
///
/// 1. Every `store_local` of a parameter-derived value was an escape. But the
///    documented native-addr-miscompile workaround (`var st = st_in`, then
///    read the fields out by name) is exactly that shape and appears in every
///    kernel callee. Parking is now TRACKED instead: the slot is tainted and
///    a reload re-enters the alias set, so `var st = st_in ... return st` is
///    still caught by the ret rule and a reload handed to a retaining callee
///    is caught by the call rule. What a taint bitmap cannot see is the
///    ADDRESS of a slot leaving the frame, so any `addr_of`/`alloca` of a
///    tainted slot (including the parameter home slots and the slot-0
///    environment slot of the closure conventions) is retention. Slot 0 as a
///    store target is publication as well. Taint is monotone: a slot reused
///    by an unrelated variable only over-taints, which flags MORE retention,
///    never less.
///
/// 2. Words loaded out of parameter-derived memory (deref_load/load_mem/
///    field_access) grew the alias set and fed every escape check. Such a
///    word endangers a caller's freed struct-literal block only if the block
///    contains a pointer into itself or into another literal block, and every
///    creation point of such a pointer is already guarded: on the caller side
///    scanLocalStructUses disqualifies a literal that is stored as a value
///    anywhere, and on the callee side the field_store/store_mem/deref_store
///    src2 rule below marks the callee retaining. So loaded words are
///    external pointers or scalars; using, passing, storing or returning them
///    does not retain the parameter block. Using a parameter-derived pointer
///    AS AN ADDRESS is a use for the same reason.
///
/// 3. Every builtin outside a small scalar allowlist was retention, which
///    caught the content-reading corpus I/O (read_byte, string_len, checked
///    arithmetic, file read/write). Only parking/destroying builtins are
///    retention now.
///
/// In addition, storing an alias INTO a local struct literal (a
/// `call_malloc(struct_alloc)` of this function - the lowering of `S{ m = m }`
/// wrapper builders) is not retention by itself: the literal joins the alias
/// set instead, so every escape route of the literal (return, store as a
/// value, parking builtin, retaining callee, published slot address) is
/// checked by the same rules. If the literal never escapes, references parked
/// inside it die with the callee's frame or with the callee's own
/// freeLocalStructsInFn release, and a literal that leaks but is unreachable
/// after return cannot observe a freed parameter block. This unwinds the
/// wrapper-builder chains (model/batch descriptors re-wrapped per kernel
/// level) that made the whole NOEMA forward/backward stack "retaining".
fn fnRetainsArgs(module: *const IRModule, fi: u32, retains: *const [ir.MAX_FNS]bool) bool {
    const f = &module.fns[fi];
    if (f.param_count == 0 or f.block_count == 0) return false;
    if (f.vreg_count >= STRUCT_ALIAS_MAX_VREGS) {
        whyRet(fi, "OVERSIZED", "-", -1, f.vreg_count);
        return true; // too big to prove
    }

    // Slots whose address is taken anywhere in the function.
    var addr_taken: SlotTaintBits = @splat(0);
    var bi_a: u32 = 0;
    while (bi_a < f.block_count) : (bi_a += 1) {
        const b_a = &f.blocks[bi_a];
        var i_a: usize = 0;
        while (i_a < b_a.inst_count) : (i_a += 1) {
            const op_a = b_a.insts[i_a].op;
            if (op_a == .addr_of or op_a == .alloca) slotTaint(&addr_taken, b_a.insts[i_a].slot);
        }
    }

    var a: AliasBits = @splat(0);
    // Local struct literals of this function: the lowering of `S { ... }` is
    // call_malloc(struct_alloc) + field_store per field. An alias stored into
    // one of these merges the literal into the alias set instead of escaping.
    var locals: AliasBits = @splat(0);
    {
        var bl: u32 = 0;
        while (bl < f.block_count) : (bl += 1) {
            const b_l = &f.blocks[bl];
            var il: usize = 0;
            while (il < b_l.inst_count) : (il += 1) {
                const in_l = &b_l.insts[il];
                if (in_l.op == .call_malloc and in_l.struct_alloc) aliasPut(&locals, in_l.dest);
            }
        }
    }
    var taint: SlotTaintBits = @splat(0);

    // Parameters arrive in local slots. Taint every parameter home slot (and
    // slot 0, the environment/argument slot of the closure conventions, which
    // the seeding below treats as a parameter source: the conservative side)
    // so a reload of the same slot ANYWHERE in the function re-enters the
    // alias set - the entry-block-only seed of the old rule missed reloads in
    // later blocks.
    slotTaint(&taint, 0);
    var pi: u32 = 0;
    const lim = @min(f.param_count + 1, 8);
    while (pi < lim) : (pi += 1) {
        // Scalar parameters (mask bit clear) cannot retain caller memory.
        // Mask bits index param_slots directly; the closure convention's
        // environment slot (param_slots[0]) is covered by bit 0, which IRGen
        // leaves set.
        if (pi < 8 and (f.param_ptr_mask & (@as(u8, 1) << @intCast(pi))) == 0) continue;
        const s = f.param_slots[pi];
        if (s == 0) continue; // slot 0 already tainted above
        if (s > 65535) {
            whyRet(fi, "SLOT_RANGE", "-", -1, @intCast(s));
            return true; // slot the u16 taint bitmap cannot name
        }
        slotTaint(&taint, @intCast(s));
    }

    // Seed the alias set from the entry block's loads of parameter slots.
    const b0 = &f.blocks[0];
    var ie: usize = 0;
    while (ie < b0.inst_count) : (ie += 1) {
        const inst = &b0.insts[ie];
        if (inst.op != .load_local or inst.slot == 0) continue;
        var pj: u32 = 0;
        while (pj < lim) : (pj += 1) {
            if (pj < 8 and (f.param_ptr_mask & (@as(u8, 1) << @intCast(pj))) == 0) continue;
            if (f.param_slots[pj] == inst.slot) {
                aliasPut(&a, inst.dest);
                break;
            }
        }
    }

    // Fused fixpoint: alias names grow through copy/phi/@ptr_add (as
    // growAliases did), slots taint through store_local of an alias, and
    // aliases grow through load_local of a tainted slot. All three are
    // monotone, so iterating to a fixed point is safe.
    var iter: u32 = 0;
    while (iter < 32) : (iter += 1) {
        var changed = false;
        var bi: u32 = 0;
        while (bi < f.block_count) : (bi += 1) {
            const b = &f.blocks[bi];
            var i: usize = 0;
            while (i < b.inst_count) : (i += 1) {
                const inst = &b.insts[i];
                switch (inst.op) {
                    .copy => {
                        if (aliasHas(&a, inst.src1) and !aliasHas(&a, inst.dest)) {
                            aliasPut(&a, inst.dest);
                            changed = true;
                        }
                        if (aliasHas(&locals, inst.src1) and !aliasHas(&locals, inst.dest)) {
                            aliasPut(&locals, inst.dest);
                            changed = true;
                        }
                    },
                    .call_ptr_add => if (inst.arg_count >= 1) {
                        if (aliasHas(&a, inst.args[0]) and !aliasHas(&a, inst.dest)) {
                            aliasPut(&a, inst.dest);
                            changed = true;
                        }
                        if (aliasHas(&locals, inst.args[0]) and !aliasHas(&locals, inst.dest)) {
                            aliasPut(&locals, inst.dest);
                            changed = true;
                        }
                    },
                    .phi => {
                        var k: u8 = 0;
                        while (k < inst.arg_count) : (k += 1) {
                            if (aliasHas(&a, inst.args[k]) and !aliasHas(&a, inst.dest)) {
                                aliasPut(&a, inst.dest);
                                changed = true;
                            }
                            if (aliasHas(&locals, inst.args[k]) and !aliasHas(&locals, inst.dest)) {
                                aliasPut(&locals, inst.dest);
                                changed = true;
                            }
                        }
                    },
                    // An alias (or another local literal already carrying an
                    // alias) stored into a local literal merges the literal
                    // into the alias set: the reference is parked inside a
                    // block whose own escape routes are checked below.
                    .field_store, .deref_store, .store_mem => {
                        const base = inst.src1;
                        const val = inst.src2;
                        if (aliasHas(&locals, base) and aliasHas(&a, val) and !aliasHas(&a, base)) {
                            aliasPut(&a, base);
                            changed = true;
                        }
                    },
                    .store_local => if (aliasHas(&a, inst.src1)) {
                        // Slot 0 is the environment slot of the calling
                        // conventions; parking a parameter-derived value there
                        // is publication, not a local copy.
                        if (inst.slot == 0) {
                            whyRet(fi, "STORE_SLOT0", "store_local", -1, 0);
                            return true;
                        }
                        if (!slotTainted(&taint, inst.slot)) {
                            slotTaint(&taint, inst.slot);
                            changed = true;
                        }
                    },
                    .load_local => if (inst.slot != 0 and slotTainted(&taint, inst.slot) and !aliasHas(&a, inst.dest)) {
                        aliasPut(&a, inst.dest);
                        changed = true;
                    },
                    else => {},
                }
            }
        }
        if (!changed) break;
    }

    // A tainted slot whose address was taken publishes everything parked in
    // it (including the parameter homes and the environment slot).
    var w: usize = 0;
    while (w < SlotTaintWords) : (w += 1) {
        if ((addr_taken[w] & taint[w]) != 0) {
            whyRet(fi, "ADDR_TAKEN", "-", -1, @intCast(w));
            return true;
        }
    }

    if (aliasEmpty(&a)) return false;

    var bi2: u32 = 0;
    while (bi2 < f.block_count) : (bi2 += 1) {
        const b = &f.blocks[bi2];
        var i: usize = 0;
        while (i < b.inst_count) : (i += 1) {
            const inst = &b.insts[i];
            switch (inst.op) {
                .ret => if (aliasHas(&a, inst.src1)) {
                    whyRetInst(fi, "RET", bi2, i, inst);
                    return true;
                },
                // Storing the pointer AS A VALUE. The address operand (src1)
                // is a use, not retention. A store whose base is a local
                // struct literal was already merged into the alias set by the
                // fixpoint: the reference dies with the literal, whose own
                // escape routes are checked here, so the store itself must
                // not fire.
                .store_mem => if (aliasHas(&a, inst.src2) and !aliasHas(&locals, inst.src1)) {
                    whyRetInst(fi, "STORE_MEM", bi2, i, inst);
                    return true;
                },
                .field_store => if (aliasHas(&a, inst.src2) and !aliasHas(&locals, inst.src1)) {
                    whyRetInst(fi, "FIELD_STORE", bi2, i, inst);
                    return true;
                },
                .deref_store => if (aliasHas(&a, inst.src2) and !aliasHas(&locals, inst.src1)) {
                    whyRetInst(fi, "DEREF_STORE_VALUE", bi2, i, inst);
                    return true;
                },
                // Parking is tracked through the taint fixpoint above; the
                // addr_of/alloca publication case is the intersection check.
                .store_local, .addr_of, .alloca, .load_local => {},
                .call => {
                    if (!anyArgAlias(inst, &a)) continue;
                    const c = inst.callee_fn_idx;
                    if (c < 0 or c >= ir.MAX_FNS) {
                        whyRet(fi, "CALL_UNRESOLVED", "call", c, -1);
                        return true;
                    }
                    if (retains[@intCast(c)]) {
                        whyRetInst(fi, "CALL_RETAINING", bi2, i, inst);
                        return true;
                    }
                },
                else => {
                    if (isParkingBuiltin(inst.op) and (instTouchesAlias(inst, &a) or
                        aliasHas(&a, inst.src1) or aliasHas(&a, inst.src2)))
                    {
                        whyRetInst(fi, "PARKING_BUILTIN", bi2, i, inst);
                        return true;
                    }
                },
            }
        }
    }
    return false;
}

/// Index of the last use of the struct block inside `def_block`, or null when
/// the block may still be reachable after that point. `def_pos` is the floor:
/// a block whose fields are never read is still released, right where it was
/// built.
fn scanWhy(fi: u32, def_v: u16, reason: []const u8, bi: u32, i: usize, inst: *const ir.IRInst) void {
    if (whyRetainsEnabled()) std.debug.print("SCANWHY[{d}] v={d} {s} op={s} b={d} i={d} src1={d} src2={d} callee={d}\n", .{ fi, def_v, reason, @tagName(inst.op), bi, i, inst.src1, inst.src2, inst.callee_fn_idx });
}

/// Blocks reachable from `def_block` through single-predecessor edges: each
/// executes exactly once per execution of its predecessor, so an insertion
/// point inside the chain runs at exactly the definition's frequency - the
/// per-iteration case the old same-block-only rule rejected (def and uses in
/// adjacent loop-body blocks). A backedge INTO a chain block gives it a
/// second predecessor and ends the chain there, which rules out both
/// re-execution without redefinition (double free) and nested-loop frequency
/// mismatch.
fn buildDefChain(f: *const IRFn, def_block: u32, chain: *[ir.MAX_BLOCKS_PER_FN]bool, pred_cnt: *const [ir.MAX_BLOCKS_PER_FN]u8, preds: *const [ir.MAX_BLOCKS_PER_FN][8]u32) void {
    @memset(chain[0..f.block_count], false);
    chain[def_block] = true;
    var cur: u32 = def_block;
    while (true) {
        // find the unique successor of cur
        const b = &f.blocks[cur];
        if (b.inst_count == 0) break;
        const term = &b.insts[b.inst_count - 1];
        var succ: u32 = std.math.maxInt(u32);
        var n_succ: u8 = 0;
        if (term.op == .jump and term.target_block < f.block_count) {
            succ = term.target_block;
            n_succ = 1;
        } else if (term.op == .cond_jump) {
            n_succ = 2; // two distinct targets: no unique successor
            if (term.target_block == term.alt_block and term.target_block < f.block_count) {
                succ = term.target_block;
                n_succ = 1;
            }
        } else break; // ret/trap: chain ends
        if (n_succ != 1 or succ >= f.block_count) break;
        if (chain[succ]) break; // cycle back into the chain: stop
        if (pred_cnt[succ] != 1 or preds[succ][0] != cur) break;
        chain[succ] = true;
        cur = succ;
    }
}

const ScanHit = struct { blk: u32, pos: usize };

fn scanLocalStructUses(
    f: *const IRFn,
    fi: u32,
    def_block: u32,
    def_pos: usize,
    def_v: u16,
    a: *const AliasBits,
    retains: *const [ir.MAX_FNS]bool,
    addr_taken: *const SlotTaintBits,
    chain: *const [ir.MAX_BLOCKS_PER_FN]bool,
) ?ScanHit {
    // Last use, tracked per chain block; the insertion goes into the deepest
    // chain block that holds a use, right after its last use there.
    var last_pos: [ir.MAX_BLOCKS_PER_FN]i32 = undefined;
    for (0..f.block_count) |k| last_pos[k] = -1;
    last_pos[def_block] = @intCast(def_pos);
    var deepest_use: u32 = def_block;
    var bi: u32 = 0;
    while (bi < f.block_count) : (bi += 1) {
        const b = &f.blocks[bi];
        var i: usize = 0;
        while (i < b.inst_count) : (i += 1) {
            const inst = &b.insts[i];
            if (!instTouchesAlias(inst, a)) continue;
            // The allocation (or the fresh-returning call) defines the value;
            // it is not a use of it.
            if ((inst.op == .call_malloc or inst.op == .call) and inst.dest == def_v) continue;
            // Uses outside the definition's single-predecessor chain make the
            // value live-out with no insertion point at matching frequency.
            if (!chain[bi]) {
                scanWhy(fi, def_v, "CROSS_BLOCK", bi, i, inst);
                return null;
            }
            switch (inst.op) {
                .copy, .phi, .call_ptr_add => {},
                .field_access, .load_mem => if (!aliasHas(a, inst.src1)) {
                    scanWhy(fi, def_v, "ACCESS_NOT_BASE", bi, i, inst);
                    return null;
                },
                .field_store => {
                    // Writing the pointer into another object publishes it.
                    if (aliasHas(a, inst.src2)) {
                        scanWhy(fi, def_v, "STORE_AS_VALUE", bi, i, inst);
                        return null;
                    }
                    if (!aliasHas(a, inst.src1)) {
                        scanWhy(fi, def_v, "STORE_OTHER", bi, i, inst);
                        return null;
                    }
                },
                .call => {
                    if (!anyArgAlias(inst, a)) {
                        scanWhy(fi, def_v, "CALL_NOT_ARG", bi, i, inst);
                        return null;
                    }
                    const c = inst.callee_fn_idx;
                    if (c < 0 or c >= ir.MAX_FNS) {
                        scanWhy(fi, def_v, "CALL_UNRESOLVED", bi, i, inst);
                        return null;
                    }
                    if (retains[@intCast(c)]) {
                        scanWhy(fi, def_v, "CALL_RETAINING", bi, i, inst);
                        return null;
                    }
                },
                // `var s = <literal>`: parking in a plain local slot keeps the
                // block frame-local; growAliases already re-aliased the
                // reloads. Parking in a slot whose address was taken could
                // publish the block through that address.
                .store_local => {
                    if (!aliasHas(a, inst.src1)) {
                        scanWhy(fi, def_v, "STORE_LOCAL_OTHER", bi, i, inst);
                        return null;
                    }
                    if (slotTainted(addr_taken, inst.slot)) {
                        scanWhy(fi, def_v, "STORE_LOCAL_ADDR_TAKEN", bi, i, inst);
                        return null;
                    }
                },
                .load_local => {}, // reload of the parked block (dest in a)
                else => {
                    scanWhy(fi, def_v, "OTHER_OP", bi, i, inst);
                    return null;
                },
            }
            const idx: i32 = @intCast(i);
            if (idx > last_pos[bi]) last_pos[bi] = idx;
        }
    }
    // Deepest chain block holding a use: walk the chain order. Chain blocks
    // are contiguous in the walk because each has exactly one predecessor,
    // but block INDICES need not follow flow - recompute the chain order.
    {
        var cur: u32 = def_block;
        var seen: u32 = 0;
        while (seen < f.block_count) : (seen += 1) {
            if (last_pos[cur] >= 0) deepest_use = cur;
            const b = &f.blocks[cur];
            if (b.inst_count == 0) break;
            const term = &b.insts[b.inst_count - 1];
            var succ: u32 = std.math.maxInt(u32);
            if (term.op == .jump and term.target_block < f.block_count) succ = term.target_block;
            if (succ >= f.block_count or !chain[succ]) break;
            cur = succ;
        }
    }
    return ScanHit{ .blk = deepest_use, .pos = @intCast(last_pos[deepest_use]) };
}

/// Fallback scan for literals whose uses span several blocks (built in a loop
/// preheader, consumed in the body): no single in-block point runs exactly
/// once after the last use, but every function return does. If EVERY use is
/// benign - reads, field writes into the literal, benign stores, parking in
/// plain slots, and calls that provably do not retain - the block can be
/// released right before each `ret`. Exactly one ret executes per call, so
/// the free runs at most once, and any path that never returns (loop, trap,
/// panic) simply leaks, which is safe. Returning the literal, storing it as a
/// value, or any unclassified use disqualifies.
fn scanForExitFree(
    f: *const IRFn,
    fi: u32,
    def_v: u16,
    a: *const AliasBits,
    retains: *const [ir.MAX_FNS]bool,
    addr_taken: *const SlotTaintBits,
) bool {
    var bi: u32 = 0;
    while (bi < f.block_count) : (bi += 1) {
        const b = &f.blocks[bi];
        var i: usize = 0;
        while (i < b.inst_count) : (i += 1) {
            const inst = &b.insts[i];
            if (!instTouchesAlias(inst, a)) continue;
            if ((inst.op == .call_malloc or inst.op == .call) and inst.dest == def_v) continue;
            const ok = switch (inst.op) {
                .copy, .phi, .call_ptr_add, .load_local => true,
                .field_access, .load_mem, .deref_load => aliasHas(a, inst.src1),
                .field_store => aliasHas(a, inst.src1) and !aliasHas(a, inst.src2),
                .deref_store, .store_mem => aliasHas(a, inst.src1) and !aliasHas(a, inst.src2),
                .store_local => aliasHas(a, inst.src1) and !slotTainted(addr_taken, inst.slot),
                .call => blk: {
                    if (!anyArgAlias(inst, a)) break :blk false;
                    const c = inst.callee_fn_idx;
                    if (c < 0 or c >= ir.MAX_FNS) break :blk false;
                    break :blk !retains[@intCast(c)];
                },
                else => false,
            };
            if (!ok) {
                scanWhy(fi, def_v, "EXITFREE_REJECT", bi, i, inst);
                return false;
            }
        }
    }
    return true;
}

const DomWords = (ir.MAX_BLOCKS_PER_FN + 63) / 64;
const DomBits = [DomWords]u64;

fn domHas(d: *const DomBits, b: u32) bool {
    return (d[b >> 6] & (@as(u64, 1) << @intCast(b & 63))) != 0;
}

fn domPut(d: *DomBits, b: u32) void {
    d[b >> 6] |= (@as(u64, 1) << @intCast(b & 63));
}

/// Iterative block-dominator fixpoint over the explicit terminator edges.
/// Unreachable blocks end up with dom = {self}, so they never qualify as
/// dominated by a definition block - the conservative side for free
/// insertion (a skipped free leaks, which is safe).
fn collectPreds(f: *const IRFn, preds: *[ir.MAX_BLOCKS_PER_FN][8]u32, pred_cnt: *[ir.MAX_BLOCKS_PER_FN]u8) void {
    for (0..ir.MAX_BLOCKS_PER_FN) |b| pred_cnt[b] = 0;
    var bi: u32 = 0;
    while (bi < f.block_count) : (bi += 1) {
        const b = &f.blocks[bi];
        if (b.inst_count == 0) continue;
        const term = &b.insts[b.inst_count - 1];
        var k: u8 = 0;
        while (k < 2) : (k += 1) {
            const t: u16 = if (k == 0) term.target_block else term.alt_block;
            const has_t = if (k == 0) term.op == .jump or term.op == .cond_jump else term.op == .cond_jump;
            if (!has_t or t >= f.block_count) continue;
            if (pred_cnt[t] < 8) {
                preds[t][pred_cnt[t]] = bi;
                pred_cnt[t] += 1;
            }
        }
    }
}

fn computeBlockDom(f: *const IRFn, dom: *[ir.MAX_BLOCKS_PER_FN]DomBits) void {
    var preds: [ir.MAX_BLOCKS_PER_FN][8]u32 = undefined;
    var pred_cnt: [ir.MAX_BLOCKS_PER_FN]u8 = undefined;
    var reachable: [ir.MAX_BLOCKS_PER_FN]bool = undefined;
    for (0..ir.MAX_BLOCKS_PER_FN) |b| {
        reachable[b] = false;
        dom[b] = @splat(0);
    }
    collectPreds(f, &preds, &pred_cnt);
    // Reachability from the entry block.
    {
        var stack: [ir.MAX_BLOCKS_PER_FN]u32 = undefined;
        var sp: usize = 0;
        reachable[0] = true;
        stack[sp] = 0;
        sp += 1;
        while (sp > 0) {
            sp -= 1;
            const cb = stack[sp];
            const b = &f.blocks[cb];
            if (b.inst_count == 0) continue;
            const term = &b.insts[b.inst_count - 1];
            var k: u8 = 0;
            while (k < 2) : (k += 1) {
                const t: u16 = if (k == 0) term.target_block else term.alt_block;
                const has_t = if (k == 0) term.op == .jump or term.op == .cond_jump else term.op == .cond_jump;
                if (!has_t or t >= f.block_count or reachable[t]) continue;
                reachable[t] = true;
                stack[sp] = t;
                sp += 1;
            }
        }
    }
    for (0..f.block_count) |b| {
        dom[b] = @splat(0);
        if (b != 0 and reachable[b]) {
            for (0..DomWords) |w| dom[b][w] = ~@as(u64, 0);
        }
        domPut(&dom[b], @intCast(b));
    }
    var iter: u32 = 0;
    while (iter < 256) : (iter += 1) {
        var changed = false;
        for (1..f.block_count) |b| {
            if (!reachable[b]) continue;
            var inter: DomBits = @splat(~@as(u64, 0));
            var any_pred = false;
            var pi: u8 = 0;
            while (pi < pred_cnt[b]) : (pi += 1) {
                const p = preds[b][pi];
                if (!reachable[p]) continue;
                any_pred = true;
                for (0..DomWords) |w| inter[w] &= dom[p][w];
            }
            if (!any_pred) continue;
            // dom[b] = {b} | inter
            var nb: DomBits = inter;
            nb[b >> 6] |= (@as(u64, 1) << @intCast(b & 63));
            for (0..DomWords) |w| {
                if (dom[b][w] != nb[w]) {
                    dom[b][w] = nb[w];
                    changed = true;
                }
            }
        }
        if (!changed) break;
    }
}

fn freeLocalStructsInFn(f: *IRFn, fi: u32, retains: *const [ir.MAX_FNS]bool, fresh_ret: *const [ir.MAX_FNS]bool) bool {
    if (f.vreg_count >= STRUCT_ALIAS_MAX_VREGS) return false;
    var changed = false;
    var addr_taken: SlotTaintBits = @splat(0);
    var have_addr_taken = false;
    var dom: [ir.MAX_BLOCKS_PER_FN]DomBits = undefined;
    var have_dom = false;
    var preds: [ir.MAX_BLOCKS_PER_FN][8]u32 = undefined;
    var pred_cnt: [ir.MAX_BLOCKS_PER_FN]u8 = undefined;
    var have_preds = false;
    var chain: [ir.MAX_BLOCKS_PER_FN]bool = undefined;
    // Blocks and candidates are walked backwards: an insertion shifts only the
    // instructions after it, which have already been examined.
    var bi_i: i32 = @intCast(f.block_count);
    while (bi_i > 0) {
        bi_i -= 1;
        const bi: u32 = @intCast(bi_i);
        var ii: i32 = @intCast(f.blocks[bi].inst_count);
        while (ii > 0) {
            ii -= 1;
            const pos: usize = @intCast(ii);
            const inst = f.blocks[bi].insts[pos];
            const is_local_lit = inst.op == .call_malloc and inst.struct_alloc and inst.arg_count == 1; // IRGen's shape
            const is_fresh_call = inst.op == .call and inst.dest != 0 and
                inst.callee_fn_idx >= 0 and inst.callee_fn_idx < ir.MAX_FNS and
                fresh_ret[@intCast(inst.callee_fn_idx)];
            if (!is_local_lit and !is_fresh_call) continue;
            if (inst.dest == 0) continue;
            var a: AliasBits = @splat(0);
            aliasPut(&a, inst.dest);
            growAliases(f, &a);
            if (!have_addr_taken) {
                collectAddrTakenSlots(f, &addr_taken);
                have_addr_taken = true;
            }
            if (!have_preds) {
                collectPreds(f, &preds, &pred_cnt);
                have_preds = true;
            }
            buildDefChain(f, bi, &chain, &pred_cnt, &preds);
            const last = scanLocalStructUses(f, fi, bi, pos, inst.dest, &a, retains, &addr_taken, &chain) orelse {
                // Cross-block or otherwise unplaceable literal: try the
                // free-at-exit fallback (never for literals that escape).
                if (!scanForExitFree(f, fi, inst.dest, &a, retains, &addr_taken)) continue;
                if (!have_dom) {
                    computeBlockDom(f, &dom);
                    have_dom = true;
                }
                var rbi_i: i32 = @intCast(f.block_count);
                while (rbi_i > 0) {
                    rbi_i -= 1;
                    const rb = &f.blocks[@intCast(rbi_i)];
                    // The free must run only where the definition already ran:
                    // rets in blocks not dominated by the def block (early
                    // error returns before the allocation) would free an
                    // undefined vreg.
                    if (!domHas(&dom[@intCast(rbi_i)], bi)) continue;
                    var ri_i: i32 = @intCast(rb.inst_count);
                    while (ri_i > 0) {
                        ri_i -= 1;
                        const rpos: usize = @intCast(ri_i);
                        if (rb.insts[rpos].op != .ret) continue;
                        if (rbi_i >= 0 and @as(u32, @intCast(rbi_i)) == bi and rpos < pos) continue; // ret before the def in the def block
                        if (@as(u32, rb.inst_count) + 1 > MAX_INSTS_PER_BLOCK) continue;
                        var k: u16 = rb.inst_count;
                        while (k > rpos) : (k -= 1) rb.insts[k] = rb.insts[k - 1];
                        var freeargs: [8]u16 = @splat(0);
                        freeargs[0] = inst.dest;
                        rb.insts[rpos] = .{ .op = .call_free, .args = freeargs, .arg_count = 1 };
                        rb.inst_count += 1;
                        changed = true;
                    }
                }
                continue;
            };
            const ins: usize = last.pos + 1;
            const b = &f.blocks[last.blk];
            if (ins >= b.inst_count) continue; // would land after the terminator
            if (@as(u32, b.inst_count) + 1 > MAX_INSTS_PER_BLOCK) continue;
            var k: u16 = b.inst_count;
            while (k > ins) : (k -= 1) b.insts[k] = b.insts[k - 1];
            var args: [8]u16 = @splat(0);
            args[0] = inst.dest;
            b.insts[ins] = .{ .op = .call_free, .args = args, .arg_count = 1 };
            b.inst_count += 1;
            changed = true;
        }
    }
    return changed;
}

/// True when a struct literal minted inside `f` can still be referenced
/// somewhere after `f` returns, OTHER than through the return value itself:
/// stored as a value into memory that is not one of `f`'s own literals
/// (`p.cached = s` into a caller-owned aggregate), handed to a retaining or
/// unresolved callee or a parking/destroying builtin, or published through
/// the address of a slot it was parked in. The scan mirrors fnRetainsArgs
/// with the literal set as the seed and `ret` allowed (returning the literal
/// is the ownership transfer this classification is about, not an escape).
fn fnFreshLiteralsEscape(f: *const IRFn, retains: *const [ir.MAX_FNS]bool) bool {
    var a: AliasBits = @splat(0);
    var locals: AliasBits = @splat(0);
    var addr_taken: SlotTaintBits = @splat(0);
    var taint: SlotTaintBits = @splat(0);
    var bi: u32 = 0;
    while (bi < f.block_count) : (bi += 1) {
        const b = &f.blocks[bi];
        var i: usize = 0;
        while (i < b.inst_count) : (i += 1) {
            const inst = &b.insts[i];
            if (inst.op == .call_malloc and inst.struct_alloc and inst.dest != 0) {
                aliasPut(&a, inst.dest);
                aliasPut(&locals, inst.dest);
            }
            if (inst.op == .addr_of or inst.op == .alloca) slotTaint(&addr_taken, inst.slot);
        }
    }
    if (aliasEmpty(&a)) return false;
    // Slot-flow fixpoint (parking a literal in a slot, reloading it).
    var iter: u32 = 0;
    while (iter < 32) : (iter += 1) {
        var changed = false;
        bi = 0;
        while (bi < f.block_count) : (bi += 1) {
            const b = &f.blocks[bi];
            var i: usize = 0;
            while (i < b.inst_count) : (i += 1) {
                const inst = &b.insts[i];
                var from: u16 = 0;
                switch (inst.op) {
                    .copy => {
                        if (aliasHas(&a, inst.src1)) from = inst.dest;
                    },
                    .call_ptr_add => {
                        if (inst.arg_count >= 1 and aliasHas(&a, inst.args[0])) from = inst.dest;
                    },
                    .phi => {
                        var k: u8 = 0;
                        while (k < inst.arg_count) : (k += 1) {
                            if (aliasHas(&a, inst.args[k])) {
                                from = inst.dest;
                                break;
                            }
                        }
                    },
                    .store_local => if (aliasHas(&a, inst.src1)) {
                        if (inst.slot == 0) return true; // environment slot publication
                        if (!slotTainted(&taint, inst.slot)) {
                            slotTaint(&taint, inst.slot);
                            changed = true;
                        }
                    },
                    .load_local => {
                        if (inst.slot != 0 and slotTainted(&taint, inst.slot)) from = inst.dest;
                    },
                    else => {},
                }
                if (from != 0 and !aliasHas(&a, from)) {
                    aliasPut(&a, from);
                    changed = true;
                }
            }
        }
        if (!changed) break;
    }
    var w: usize = 0;
    while (w < SlotTaintWords) : (w += 1) {
        if ((addr_taken[w] & taint[w]) != 0) return true;
    }
    bi = 0;
    while (bi < f.block_count) : (bi += 1) {
        const b = &f.blocks[bi];
        var i: usize = 0;
        while (i < b.inst_count) : (i += 1) {
            const inst = &b.insts[i];
            switch (inst.op) {
                .store_mem, .field_store, .deref_store => {
                    // Stored as a value into memory that is not one of f's
                    // own literals: the reference outlives the call.
                    if (aliasHas(&a, inst.src2) and !aliasHas(&locals, inst.src1)) return true;
                },
                .call => {
                    if (anyArgAlias(inst, &a)) {
                        const c = inst.callee_fn_idx;
                        if (c < 0 or c >= ir.MAX_FNS) return true;
                        if (retains[@intCast(c)]) return true;
                    }
                },
                .ret, .store_local, .addr_of, .alloca, .load_local => {},
                else => {
                    if (isParkingBuiltin(inst.op) and (instTouchesAlias(inst, &a) or
                        aliasHas(&a, inst.src1) or aliasHas(&a, inst.src2))) return true;
                },
            }
        }
    }
    return false;
}

/// True when EVERY `ret` of `f` returns a struct literal allocated inside `f`
/// (a `call_malloc(struct_alloc)` dest), at least one ret does, and no
/// literal escapes except through the return value. The caller then owns the
/// returned block outright. Callees that mix literal and scalar returns are
/// rejected: the IR is untyped, so the caller could not tell the cases apart.
/// A literal that absorbed a parameter alias (merge rule) would make `f`
/// retaining through the ret check in fnRetainsArgs, which is excluded here
/// as well, so the returned block never carries caller-owned references
/// whose lifetime the caller could not track itself.
fn fnReturnsFreshOnly(module: *const IRModule, fi: u32, retains: *const [ir.MAX_FNS]bool) bool {
    if (retains[fi]) return false; // conservative: callers already treat it as unsafe
    const f = &module.fns[fi];
    if (f.block_count == 0 or f.vreg_count >= STRUCT_ALIAS_MAX_VREGS) return false;
    var lits: AliasBits = @splat(0);
    var n_lits: u32 = 0;
    var bi: u32 = 0;
    while (bi < f.block_count) : (bi += 1) {
        const b = &f.blocks[bi];
        var i: usize = 0;
        while (i < b.inst_count) : (i += 1) {
            if (b.insts[i].op == .call_malloc and b.insts[i].struct_alloc and b.insts[i].dest != 0) {
                aliasPut(&lits, b.insts[i].dest);
                n_lits += 1;
            }
        }
    }
    if (n_lits == 0) return false;
    var saw_fresh_ret = false;
    bi = 0;
    while (bi < f.block_count) : (bi += 1) {
        const b = &f.blocks[bi];
        var i: usize = 0;
        while (i < b.inst_count) : (i += 1) {
            if (b.insts[i].op != .ret) continue;
            if (!aliasHas(&lits, b.insts[i].src1)) return false; // scalar or aliased return
            saw_fresh_ret = true;
        }
    }
    if (!saw_fresh_ret) return false;
    return !fnFreshLiteralsEscape(f, retains);
}

pub fn freeProvenLocalStructs(module: *IRModule) bool {
    var retains: [ir.MAX_FNS]bool = @splat(false);
    var iter: u32 = 0;
    while (iter < 8) : (iter += 1) {
        var changed = false;
        var fi: u32 = 0;
        while (fi < module.fn_count) : (fi += 1) {
            if (retains[fi]) continue;
            if (fnRetainsArgs(module, fi, &retains)) {
                retains[fi] = true;
                changed = true;
            }
        }
        if (!changed) break;
    }
    // Second ownership class: blocks a callee minted and RETURNED. The
    // caller owns them from the call's return value onwards; without this
    // pass nothing in the language ever frees them (measured: the dominant
    // remaining leak on the training hot path, one result struct per slice).
    var fresh_ret: [ir.MAX_FNS]bool = @splat(false);
    {
        var fk: u32 = 0;
        while (fk < module.fn_count) : (fk += 1) fresh_ret[fk] = fnReturnsFreshOnly(module, fk, &retains);
    }
    const dbg = (util.getEnv("LIR_OPTDBG_STRUCTS") != null);
    var any = false;
    var fj: u32 = 0;
    while (fj < module.fn_count) : (fj += 1) {
        const f = &module.fns[fj];
        var n_allocs_before: u32 = 0;
        var n_frees_before: u32 = 0;
        if (dbg) {
            var bi: u32 = 0;
            while (bi < f.block_count) : (bi += 1) {
                var i: usize = 0;
                while (i < f.blocks[bi].inst_count) : (i += 1) {
                    if (f.blocks[bi].insts[i].op == .call_malloc and f.blocks[bi].insts[i].struct_alloc) n_allocs_before += 1;
                    if (f.blocks[bi].insts[i].op == .call_free) n_frees_before += 1;
                }
            }
        }
        const did = freeLocalStructsInFn(f, fj, &retains, &fresh_ret);
        if (did) any = true;
        if (dbg and n_allocs_before > 0) {
            var n_frees_after: u32 = 0;
            var bi2: u32 = 0;
            while (bi2 < f.block_count) : (bi2 += 1) {
                var ix2: usize = 0;
                while (ix2 < f.blocks[bi2].inst_count) : (ix2 += 1) {
                    if (f.blocks[bi2].insts[ix2].op == .call_free) n_frees_after += 1;
                }
            }
            const reason = if (f.vreg_count >= STRUCT_ALIAS_MAX_VREGS) "OVERSIZED" else if (retains[fj]) "RETAINS" else "ok";
            var nm: []const u8 = "?";
            if (f.source_id < module.source_count) {
                const stext = module.sources[f.source_id];
                if (f.name_start + f.name_len <= stext.len) nm = stext[f.name_start .. f.name_start + f.name_len];
            }
            std.debug.print("OPTDBG[{d}] {s} vregs={d} struct_allocs={d} inserted_frees={d} status={s}\n", .{ fj, nm, f.vreg_count, n_allocs_before, n_frees_after - n_frees_before, reason });
        }
    }
    return any;
}
