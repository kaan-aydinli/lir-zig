// ════════════════════════════════════════════════════════════════════════════
// IR GENERATOR — Lowers AST + SemaInfo into CFG Basic-Block IR
// ════════════════════════════════════════════════════════════════════════════

const std = @import("std");
const util = @import("util.zig");
const lex = @import("lexer.zig");
const parser = @import("parser.zig");
const ir = @import("kor/ir.zig");
const sema_mod = @import("sema.zig");
const diag_mod = @import("diag.zig");
const target_mod = @import("target.zig");

const TokenKind = lex.TokenKind;
const AST = parser.AST;
const ASTNode = parser.ASTNode;
const NodeKind = parser.NodeKind;
const IRInst = ir.IRInst;
const IROp = ir.IROp;
const IRFn = ir.IRFn;
const IRModule = ir.IRModule;
const MAX_INSTS_PER_BLOCK = ir.MAX_INSTS_PER_BLOCK;
const MAX_BLOCKS_PER_FN = ir.MAX_BLOCKS_PER_FN;
const MAX_FNS = ir.MAX_FNS;
const SemaInfo = sema_mod.SemaInfo;
const DiagList = diag_mod.DiagList;

const eql = util.eql;

pub const IRGenError = error{
    TooManyFunctions,
    TooManyBlocks,
    TooManyLocals,
    TooManyArgs,
    UndefinedVariable,
    UndefinedFunctionCall,
    CapacityOverflow,
    InvalidConstruct,
    /// The program uses a construct the selected target cannot provide.
    Unsupported,
    MissingMain,
};

pub const IRGen = struct {
    ast: *const AST,
    mod: *IRModule,
    src: []const u8,
    sema_info: ?*const SemaInfo = null,
    diag: ?*DiagList = null,
    target: target_mod.Target = target_mod.Target.host(),

    cur_fn_idx: u32 = 0,
    cur_block_idx: u16 = 0,
    next_vreg: u16 = 1,

    /// Per-vreg index guards, requested by `emitFixedArrayBoundsCheck` and
    /// emitted inline by `emitPtrIndexGuard` at the access that uses the
    /// index. `0` means no guard; `n` means "element width is 1 << (n - 1)",
    /// i.e. the shifted index must stay below the addressable limit.
    idx_guard_shift: [4096]u16 = @splat(0),
    /// Per-vreg exact length guard for a fixed array: `n - 1` is the length
    /// the index must stay below. `0` means no guard.
    idx_guard_len: [4096]u16 = @splat(0),

    // Scoped local symbol table
    local_names: [512][]const u8 = undefined,
    local_slots: [512]u16 = undefined,
    local_depths: [512]u32 = undefined,
    local_count: u32 = 0,
    scope_depth: u32 = 0,

    // Loop break/continue target stack
    loop_break: [32]u16 = undefined,
    loop_continue: [32]u16 = undefined,
    loop_scope_depths: [32]u32 = undefined,
    /// Label of the loop at the same stack slot ("" = unlabelled), from the
    /// loop node's extra_text span when flags bit3 is set.
    loop_labels: [32][]const u8 = @splat(""),
    loop_depth: u32 = 0,

    // Defer LIFO stack
    defer_stmts: [64]u32 = undefined,
    defer_scopes: [64]u32 = undefined,
    defer_count: u32 = 0,

    // Closure / function-value wrapper mapping
    fn_wrappers: [MAX_FNS]i32 = @splat(-1),
    wrapper_target_fn: [MAX_FNS]i32 = @splat(-1),

    first_error: ?IRGenError = null,

    pub fn init(ast: *const AST, mod: *IRModule, src: []const u8) IRGen {
        return .{
            .ast = ast,
            .mod = mod,
            .src = src,
        };
    }

    pub fn initWithContext(ast: *const AST, mod: *IRModule, src: []const u8, sema_info: ?*const SemaInfo, diag: ?*DiagList) IRGen {
        return .{
            .ast = ast,
            .mod = mod,
            .src = src,
            .sema_info = sema_info,
            .diag = diag,
        };
    }

    fn recordError(self: *IRGen, err: IRGenError, line: u32, col: u32, comptime fmt: []const u8, args: anytype) void {
        self.recordErrorAt(err, 0, line, col, fmt, args);
    }

    /// Stable diagnostic code for the lowering failures a user can trigger.
    fn codeFor(err: IRGenError) diag_mod.Code {
        return switch (err) {
            error.Unsupported => .target_missing_builtin,
            error.MissingMain => .driver_missing_main,
            else => .internal,
        };
    }

    fn recordErrorAt(self: *IRGen, err: IRGenError, source_id: u32, line: u32, col: u32, comptime fmt: []const u8, args: anytype) void {
        if (self.first_error == null) self.first_error = err;
        if (self.diag) |d| {
            var buf: [192]u8 = undefined;
            const msg = std.fmt.bufPrint(&buf, fmt, args) catch buf[0..];
            _ = d.push(codeFor(err), .err, source_id, line, col, 1, msg);
        } else {
            util.printErr("IR error at line ");
            util.printErrUsize(line);
            util.printErr(": ");
            var buf: [192]u8 = undefined;
            const msg = std.fmt.bufPrint(&buf, fmt, args) catch buf[0..];
            util.printErr(msg);
            util.printErr("\n");
        }
    }

    fn srcText(self: *const IRGen, start: u32, length: u32, source_id: u32) []const u8 {
        if (source_id == parser.SYNTH_SOURCE_ID or (self.ast.source_count > 0 and source_id < self.ast.source_count)) {
            return self.ast.nodeTextSrcFrom(start, length, source_id);
        }
        const s: usize = start;
        const l: usize = length;
        if (s <= self.src.len and l <= self.src.len - s) return self.src[s..][0..l];
        return "";
    }

    fn nodeText(self: *const IRGen, idx: u32) []const u8 {
        if (idx == 0 or idx >= self.ast.count) return "";
        const n = self.ast.nodes[idx];
        return self.srcText(n.text_start, n.text_len, n.source_id);
    }

    /// Label of a loop node: its extra_text span when flags bit3 is set.
    fn loopLabelOf(self: *const IRGen, idx: u32) []const u8 {
        if (idx == 0 or idx >= self.ast.count) return "";
        const n = self.ast.nodes[idx];
        if ((n.flags & 8) == 0 or n.extra_text_len == 0) return "";
        return self.srcText(n.extra_text_start, n.extra_text_len, n.source_id);
    }

    /// Resolve a break/continue node's target loop slot: the innermost loop,
    /// or the innermost loop carrying the node's label (flags bit0).
    fn resolveLoopTarget(self: *IRGen, idx: u32, node: ASTNode) ?u32 {
        if (self.loop_depth == 0) return null;
        if ((node.flags & 1) == 0) return self.loop_depth - 1;
        const name = self.nodeText(idx);
        var k = self.loop_depth;
        while (k > 0) {
            k -= 1;
            if (eql(self.loop_labels[k], name)) return k;
        }
        self.recordErrorAt(error.InvalidConstruct, node.source_id, node.line, node.col, "no enclosing loop is labelled '{s}'", .{name});
        return null;
    }

    fn curFn(self: *IRGen) *IRFn {
        return &self.mod.fns[self.cur_fn_idx];
    }

    /// Emit the inline guard recorded for `idx_v`, if any, and clear it.
    ///
    /// This is the whole point of the deferred form: the verifier lands next to
    /// the access, inside the same basic block, so the loop body stays one
    /// straight line of code. Lowering the same check as `cond_jump ? body :
    /// trap` produced one block per array access, and the loop's live values
    /// spilled across every one of those edges.
    fn emitPtrIndexGuard(self: *IRGen, idx_v: u16, byte_width: u64) void {
        _ = byte_width; // the fixed-array check compares the index directly
        if (idx_v == 0 or idx_v >= self.idx_guard_shift.len) return;
        const g = self.idx_guard_shift[idx_v];
        const gl = self.idx_guard_len[idx_v];
        self.idx_guard_shift[idx_v] = 0;
        self.idx_guard_len[idx_v] = 0;
        if (gl != 0) {
            // Fixed array: the exact length is known, so the check is
            // `idx < len`, unsigned - which also rejects a negative index,
            // since it becomes a huge unsigned value.
            //
            // This used to be emitted as `check_ptr`, which the native backend
            // silently dropped (it fell into the `else => {}` arm), so a
            // `[N]T` local indexed out of bounds read the neighbouring stack
            // word and returned 0 at -O2. A guard that is recorded and then
            // not emitted is worse than no guard. The trap is now real
            // control flow, using the same `cond_jump ? ok : trap` shape the
            // `pre` contracts use.
            const len = gl - 1;
            // `gl - 1` is the length; `check_ptr`'s `imm` encoded `len * width`
            // so the two conventions cannot be confused. The width is 8 for
            // every `[N]T` the frontend lowers to `alloca` today.
            self.emit(.{ .op = .bounds_check, .src1 = idx_v, .src2 = self.constVregOf(@intCast(len)), .arg_count = 2 });
            return;
        }
        if (g != 0) {
            // Untyped/pointer base: the byte offset the caller forms is
            // `idx << shift`, so the guard is that the shift cannot overflow
            // the addressable 63-bit range.
            const shift: u32 = @intCast(g - 1);
            const k = self.constVregOf(@intCast(shift));
            const shifted = self.allocVreg();
            self.emit(.{ .op = .shr, .dest = shifted, .src1 = idx_v, .src2 = k });
            self.emit(.{ .op = .bounds_check, .src1 = shifted, .src2 = self.constVregOf(@as(i64, 1) << @intCast(61 - shift)), .arg_count = 2 });
        }
    }

    fn constVregOf(self: *IRGen, imm: i64) u16 {
        const v = self.allocVreg();
        self.emit(.{ .op = .const_int, .dest = v, .imm = imm });
        return v;
    }

    fn allocVreg(self: *IRGen) u16 {
        // The counter is u16: past this point it would wrap and hand out an
        // already-used register. Fail loudly instead.
        if (self.next_vreg == std.math.maxInt(u16)) {
            self.recordError(error.CapacityOverflow, 1, 1, "virtual register limit exceeded (65535 in one function)", .{});
            return 0;
        }
        const v = self.next_vreg;
        self.next_vreg += 1;
        if (self.next_vreg > self.curFn().vreg_count) {
            self.curFn().vreg_count = self.next_vreg;
        }
        return v;
    }

    fn newBlock(self: *IRGen) u16 {
        const f = self.curFn();
        if (f.block_count >= MAX_BLOCKS_PER_FN) {
            self.recordError(error.TooManyBlocks, 1, 1, "function exceeds {d} basic blocks", .{MAX_BLOCKS_PER_FN});
            return f.block_count - 1;
        }
        const bi = f.block_count;
        f.blocks[bi].label = bi;
        f.blocks[bi].inst_count = 0;
        f.block_count += 1;
        return bi;
    }

    fn blockTerminated(self: *const IRGen, bi: u16) bool {
        const f = &self.mod.fns[self.cur_fn_idx];
        if (bi >= f.block_count) return false;
        const b = &f.blocks[bi];
        if (b.inst_count == 0) return false;
        return b.insts[b.inst_count - 1].op.isTerminator();
    }

    fn emit(self: *IRGen, inst: IRInst) void {
        if (self.first_error != null) return;
        const f = self.curFn();
        var b = &f.blocks[self.cur_block_idx];
        if (b.inst_count > 0 and b.insts[b.inst_count - 1].op.isTerminator()) return;
        if (!inst.op.isTerminator() and b.inst_count >= MAX_INSTS_PER_BLOCK - 1) {
            const cont = self.newBlock();
            if (self.first_error != null) return;
            f.blocks[self.cur_block_idx].insts[b.inst_count] = .{ .op = .jump, .target_block = cont };
            f.blocks[self.cur_block_idx].inst_count += 1;
            self.cur_block_idx = cont;
            b = &f.blocks[self.cur_block_idx];
        }
        if (b.inst_count >= MAX_INSTS_PER_BLOCK) {
            self.recordError(error.CapacityOverflow, 1, 1, "basic block instruction capacity exceeded", .{});
            return;
        }
        b.insts[b.inst_count] = inst;
        b.inst_count += 1;
    }

    fn pushScope(self: *IRGen) void {
        self.scope_depth += 1;
    }

    fn emitDefersDownTo(self: *IRGen, min_scope: u32, pop_entries: bool) void {
        var i: u32 = self.defer_count;
        while (i > 0) {
            i -= 1;
            if (self.defer_scopes[i] < min_scope) break;
            const stmt_idx = self.defer_stmts[i];
            if (pop_entries) {
                self.defer_count = i;
            }
            // Temporarily hide this and inner defers while running it
            const saved_dc = self.defer_count;
            if (!pop_entries) self.defer_count = i;
            self.genStmt(stmt_idx);
            if (!pop_entries) self.defer_count = saved_dc;
        }
    }

    fn popScope(self: *IRGen) void {
        if (!self.blockTerminated(self.cur_block_idx)) {
            self.emitDefersDownTo(self.scope_depth, true);
        } else {
            while (self.defer_count > 0 and self.defer_scopes[self.defer_count - 1] >= self.scope_depth) {
                self.defer_count -= 1;
            }
        }
        while (self.local_count > 0 and self.local_depths[self.local_count - 1] == self.scope_depth) {
            self.local_count -= 1;
        }
        if (self.scope_depth > 0) self.scope_depth -= 1;
    }

    fn allocHiddenSlot(self: *IRGen) u16 {
        const f = self.curFn();
        if (f.total_locals >= 8192) {
            self.recordError(error.TooManyLocals, 1, 1, "too many local slots in function", .{});
            return 1;
        }
        f.total_locals += 1;
        return @intCast(f.total_locals);
    }

    fn allocMultiSlots(self: *IRGen, count: u32) u16 {
        const f = self.curFn();
        const n = @max(count, 1);
        if (f.total_locals + n > 8192) {
            self.recordError(error.TooManyLocals, 1, 1, "local array exceeds stack frame slot limit", .{});
            return 1;
        }
        f.total_locals += n;
        // Return lowest-address slot (highest slot index) so ascending byte offsets stay inside frame
        return @intCast(f.total_locals);
    }

    fn defineLocal(self: *IRGen, name: []const u8) u16 {
        var i: u32 = self.local_count;
        while (i > 0) {
            i -= 1;
            if (self.local_depths[i] < self.scope_depth) break;
            if (eql(self.local_names[i], name)) return self.local_slots[i];
        }
        if (self.local_count >= self.local_names.len) {
            self.recordError(error.TooManyLocals, 1, 1, "too many local variables in scope", .{});
            return 1;
        }
        const slot = self.allocHiddenSlot();
        self.local_names[self.local_count] = name;
        self.local_slots[self.local_count] = slot;
        self.local_depths[self.local_count] = self.scope_depth;
        self.local_count += 1;
        return slot;
    }

    fn findSlot(self: *const IRGen, name: []const u8) ?u16 {
        var i: u32 = self.local_count;
        while (i > 0) {
            i -= 1;
            if (eql(self.local_names[i], name)) return self.local_slots[i];
        }
        return null;
    }

    fn findFn(self: *const IRGen, name: []const u8, owner_struct_plus1: u32) ?u32 {
        for (0..self.mod.fn_count) |i| {
            const f = &self.mod.fns[i];
            if (f.owner_struct_plus1 != owner_struct_plus1) continue;
            const fn_name = self.srcText(f.name_start, f.name_len, f.source_id);
            if (eql(fn_name, name)) return @intCast(i);
        }
        return null;
    }

    fn findFnByAstIdx(self: *const IRGen, ast_idx: u32) ?u32 {
        if (ast_idx == 0) return null;
        for (0..self.mod.fn_count) |i| {
            if (self.mod.fns[i].ast_idx == ast_idx) return @intCast(i);
        }
        return null;
    }

    fn collectSynthFnsInSubtree(self: *IRGen, idx: u32, visited: []bool) void {
        if (idx == 0 or idx >= self.ast.count or idx >= visited.len) return;
        if (visited[idx]) return;
        visited[idx] = true;
        const n = self.ast.nodes[idx];
        if (n.kind == .closure_expr) {
            if (self.mod.fn_count < MAX_FNS) {
                var nbuf: [48]u8 = undefined;
                const cname = std.fmt.bufPrint(&nbuf, "__lir_closure_{d}", .{idx}) catch "__lir_closure";
                const sp = self.mod.addSynthName(cname);
                const fi = self.mod.fn_count;
                ir.IRModule.initFnSlot(&self.mod.fns[fi], sp.start, sp.len, @intCast(parser.SYNTH_SOURCE_ID), idx, 0);
                self.mod.fn_count += 1;
            }
        } else if (n.kind == .spawn_expr and n.child0 != 0 and self.ast.nodes[n.child0].kind != .closure_expr) {
            if (self.mod.fn_count < MAX_FNS) {
                var nbuf: [48]u8 = undefined;
                const sname = std.fmt.bufPrint(&nbuf, "__lir_spawn_{d}", .{idx}) catch "__lir_spawn";
                const sp = self.mod.addSynthName(sname);
                const fi = self.mod.fn_count;
                ir.IRModule.initFnSlot(&self.mod.fns[fi], sp.start, sp.len, @intCast(parser.SYNTH_SOURCE_ID), idx, 0);
                self.mod.fn_count += 1;
            }
        }
        self.collectSynthFnsInSubtree(n.child0, visited);
        self.collectSynthFnsInSubtree(n.child1, visited);
        self.collectSynthFnsInSubtree(n.child2, visited);
        if (n.kind == .list_comp and n.extra != 0) {
            self.collectSynthFnsInSubtree(n.extra, visited);
        }
        if (idx < self.ast.stmt_chains.len) {
            self.collectSynthFnsInSubtree(self.ast.stmt_chains[idx], visited);
        }
    }

    fn getOrCreateFnWrapper(self: *IRGen, target_fi: u32) ?u32 {
        if (target_fi >= MAX_FNS) return null;
        if (self.fn_wrappers[target_fi] >= 0) return @intCast(self.fn_wrappers[target_fi]);
        if (self.mod.fn_count >= MAX_FNS) {
            self.recordError(error.TooManyFunctions, 1, 1, "too many functions for closure wrapper (limit {d})", .{MAX_FNS});
            return null;
        }
        const wfi = self.mod.fn_count;
        var nbuf: [48]u8 = undefined;
        const wname = std.fmt.bufPrint(&nbuf, "__lir_wrap_{d}", .{target_fi}) catch "__lir_wrap";
        const sp = self.mod.addSynthName(wname);
        ir.IRModule.initFnSlot(&self.mod.fns[wfi], sp.start, sp.len, @intCast(parser.SYNTH_SOURCE_ID), 0, 0);
        self.wrapper_target_fn[wfi] = @intCast(target_fi);
        self.fn_wrappers[target_fi] = @intCast(wfi);
        self.mod.fn_count += 1;
        return wfi;
    }

    pub fn generate(self: *IRGen) IRGenError!void {
        self.mod.init();
        @memset(&self.fn_wrappers, -1);
        @memset(&self.wrapper_target_fn, -1);

        if (self.ast.synth_len > 0) {
            const copy_len = @min(self.ast.synth_len, @as(u32, @intCast(self.mod.synth_buf.len)));
            @memcpy(self.mod.synth_buf[0..copy_len], self.ast.synth_buf[0..copy_len]);
            self.mod.synth_len = copy_len;
        }

        if (self.ast.source_count > 0) {
            const sc_src = @min(self.ast.source_count, @as(u32, @intCast(self.mod.sources.len)));
            for (0..sc_src) |si| self.mod.sources[si] = self.ast.sources[si];
            self.mod.source_count = sc_src;
        } else if (self.src.len > 0) {
            self.mod.sources[0] = self.src;
            self.mod.source_count = 1;
        }

        const sc = @min(@as(u32, self.ast.struct_count), @as(u32, @intCast(self.ast.struct_defs.len)));
        for (0..sc) |i| {
            const sd = self.ast.struct_defs[i];
            if (sd.is_generic) continue;
            if (self.mod.struct_count >= self.mod.struct_defs.len) break;
            var si = ir.StructInfo{
                .name_start = sd.name_start,
                .name_len = sd.name_len,
                .source_id = @intCast(sd.source_id),
                .field_offsets = @splat(0),
                .field_count = sd.field_count,
                .total_size = sd.total_size,
                .is_union = sd.is_union,
            };
            const fc = @min(sd.field_count, @as(u32, 32));
            for (0..fc) |fi| si.field_offsets[fi] = sd.fields[fi].offset;
            self.mod.struct_defs[self.mod.struct_count] = si;
            self.mod.struct_count += 1;
        }

        for (1..self.ast.count) |i| {
            const n = self.ast.nodes[i];
            if (n.kind != .fn_decl or (n.flags & 64) != 0) continue;
            if (self.mod.fn_count >= MAX_FNS) {
                self.recordErrorAt(error.TooManyFunctions, n.source_id, n.line, n.col, "too many functions (limit {d})", .{MAX_FNS});
                break;
            }
            const fi = self.mod.fn_count;
            ir.IRModule.initFnSlot(&self.mod.fns[fi], n.text_start, n.text_len, @intCast(n.source_id), @intCast(i), n.extra);
            self.mod.fns[fi].ret_tag = @backingInt(n.type_tag);
            self.mod.fns[fi].ret_elem_tag = @backingInt(n.elem_type);
            if (self.ast.findAccel(@intCast(i))) |acc| {
                self.mod.fns[fi].accel = .{
                    .is_extern = acc.is_extern,
                    .is_kernel = acc.is_kernel,
                    .kernel_cluster = acc.kernel_cluster,
                    .kernel_smem_bytes = acc.kernel_smem_bytes,
                    .simd_width = acc.simd_width,
                    .is_vnni = acc.is_vnni,
                    .is_wgmma = acc.is_wgmma,
                    .wgmma_m = acc.wgmma_m,
                    .wgmma_n = acc.wgmma_n,
                    .wgmma_k = acc.wgmma_k,
                    .unroll_factor = acc.unroll_factor,
                    .fuse = acc.fuse,
                };
            }
            self.mod.fn_count += 1;
        }

        // Collect synthetic IR functions for closures & spawn blocks inside non-template functions
        var visited_buf: [parser.MAX_AST_NODES]bool = @splat(false);
        const base_fn_count = self.mod.fn_count;
        for (0..base_fn_count) |bfi| {
            const fn_ast = self.mod.fns[bfi].ast_idx;
            if (fn_ast != 0 and self.ast.nodes[fn_ast].child2 != 0) {
                self.collectSynthFnsInSubtree(self.ast.nodes[fn_ast].child2, &visited_buf);
            }
        }

        if (self.first_error) |e| return e;

        var fi: u32 = 0;
        while (fi < self.mod.fn_count) : (fi += 1) {
            self.genFn(fi);
            if (self.first_error) |e| return e;
        }
        if (self.mod.string_overflowed) {
            self.recordError(error.CapacityOverflow, 1, 1, "string table capacity exceeded", .{});
            return error.CapacityOverflow;
        }
    }

    fn genFn(self: *IRGen, fi: u32) void {
        self.cur_fn_idx = fi;
        self.next_vreg = 1;
        @memset(&self.idx_guard_shift, 0);
        @memset(&self.idx_guard_len, 0);
        self.local_count = 0;
        self.scope_depth = 0;
        self.loop_depth = 0;
        self.defer_count = 0;

        self.curFn().total_locals = 0;
        self.curFn().vreg_count = 1;
        self.curFn().block_count = 0;
        self.curFn().param_count = 0;
        @memset(&self.curFn().local_addr_taken, false);

        if (self.wrapper_target_fn[fi] >= 0) {
            const target_fi: u32 = @intCast(self.wrapper_target_fn[fi]);
            const target_fn = &self.mod.fns[target_fi];
            const uparams = @min(target_fn.param_count, 7);
            self.pushScope();
            _ = self.allocHiddenSlot(); // slot 1 = unused __env
            self.curFn().param_slots[0] = 1;
            var uargs: [8]u16 = @splat(0);
            for (0..uparams) |pi| {
                const pslot = self.allocHiddenSlot();
                self.curFn().param_slots[1 + pi] = pslot;
            }
            self.curFn().param_count = 1 + uparams;
            self.cur_block_idx = self.newBlock();
            for (0..uparams) |pi| {
                const av = self.allocVreg();
                self.emit(.{ .op = .load_local, .dest = av, .slot = @intCast(self.curFn().param_slots[1 + pi]) });
                uargs[pi] = av;
            }
            const ret_v = self.allocVreg();
            self.emit(.{
                .op = .call,
                .dest = ret_v,
                .fn_name_start = target_fn.name_start,
                .fn_name_len = @intCast(target_fn.name_len),
                .fn_source_id = target_fn.source_id,
                .callee_fn_idx = @intCast(target_fi),
                .args = uargs,
                .arg_count = @intCast(uparams),
            });
            self.popScope();
            self.emit(.{ .op = .ret, .src1 = ret_v });
            return;
        }

        const ast_idx = self.mod.fns[fi].ast_idx;
        const fn_node = self.ast.nodes[ast_idx];
        if (fn_node.kind == .closure_expr) {
            self.pushScope();
            const env_slot = self.allocHiddenSlot();
            self.curFn().param_slots[0] = env_slot;
            var pi: u32 = 1;
            var p = fn_node.child0;
            while (p != 0) : (p = self.ast.nodes[p].child1) {
                if (pi >= 8) {
                    const pn = self.ast.nodes[p];
                    self.recordErrorAt(error.TooManyArgs, pn.source_id, pn.line, pn.col, "closure exceeds 7 parameters", .{});
                    return;
                }
                const slot = self.defineLocal(self.nodeText(p));
                self.curFn().param_slots[pi] = slot;
                pi += 1;
            }
            self.curFn().param_count = pi;
            self.cur_block_idx = self.newBlock();
            if (self.sema_info) |si| {
                const cid1 = si.closure_ids[ast_idx];
                if (cid1 > 0 and cid1 - 1 < si.closure_count) {
                    const ci = si.closures[cid1 - 1];
                    if (ci.capture_count > 0) {
                        const env_v = self.allocVreg();
                        self.emit(.{ .op = .load_local, .dest = env_v, .slot = env_slot });
                        for (0..ci.capture_count) |k| {
                            const cv = self.allocVreg();
                            self.emit(.{ .op = .field_access, .dest = cv, .src1 = env_v, .field_offset = @intCast((1 + k) * 8) });
                            const cslot = self.defineLocal(ci.cap_names[k]);
                            self.emit(.{ .op = .store_local, .src1 = cv, .slot = cslot });
                        }
                    }
                }
            }
            if (fn_node.child2 != 0) {
                if (self.ast.nodes[fn_node.child2].kind == .block) {
                    self.genBlockRoot(fn_node.child2, false, true);
                } else {
                    const rv = self.genExpr(fn_node.child2);
                    if (!self.blockTerminated(self.cur_block_idx)) self.emit(.{ .op = .ret, .src1 = rv });
                }
            }
            self.popScope();
            if (!self.blockTerminated(self.cur_block_idx)) {
                const zero = self.allocVreg();
                self.emit(.{ .op = .const_int, .dest = zero, .imm = 0 });
                self.emit(.{ .op = .ret, .src1 = zero });
            }
            return;
        }

        if (fn_node.kind == .spawn_expr) {
            self.pushScope();
            const arg_slot = self.allocHiddenSlot();
            self.curFn().param_slots[0] = arg_slot;
            self.curFn().param_count = 1;
            self.cur_block_idx = self.newBlock();
            const rv = if (fn_node.child0 != 0) self.genExpr(fn_node.child0) else blk: {
                const z = self.allocVreg();
                self.emit(.{ .op = .const_int, .dest = z, .imm = 0 });
                break :blk z;
            };
            self.popScope();
            if (!self.blockTerminated(self.cur_block_idx)) {
                self.emit(.{ .op = .ret, .src1 = rv });
            }
            return;
        }

        self.pushScope();
        var p = fn_node.child0;
        var pi: u32 = 0;
        // Scalar-typed parameters (i64/f64/bool/enum) never seed the
        // retention analysis; pointer-like or unknown types do. Without sema
        // info every parameter is conservatively pointer-like.
        var ptr_mask: u8 = 0;
        var struct_mask: u8 = 0;
        while (p != 0) : (p = self.ast.nodes[p].child1) {
            if (pi >= 8) {
                const pn = self.ast.nodes[p];
                self.recordErrorAt(error.TooManyArgs, pn.source_id, pn.line, pn.col, "function exceeds 8 parameters", .{});
                return;
            }
            const slot = self.defineLocal(self.nodeText(p));
            self.curFn().param_slots[pi] = slot;
            self.curFn().param_tags[pi] = @backingInt(self.ast.nodes[p].type_tag);
            self.curFn().param_elem_tags[pi] = @backingInt(self.ast.nodes[p].elem_type);
            var is_ptr = true;
            var is_struct_val = false;
            if (self.sema_info) |si| {
                is_ptr = switch (si.node_types[p]) {
                    .int, .float, .bool, .enum_t, .void, .never => false,
                    else => true,
                };
                // Only a struct VALUE parameter is a guaranteed-valid,
                // fixed-size, non-null allocation in one chunk. A raw pointer
                // (.ptr/.ptr_float/.ptr_byte) is nullable and has a runtime
                // length the compiler cannot see, so it is excluded - see
                // section 18.4 and IRFn.param_struct_mask.
                is_struct_val = switch (si.node_types[p]) {
                    .struct_t => true,
                    else => false,
                };
            }
            if (is_ptr) ptr_mask |= @as(u8, 1) << @intCast(pi);
            if (is_struct_val) struct_mask |= @as(u8, 1) << @intCast(pi);
            pi += 1;
        }
        self.curFn().param_count = pi;
        self.curFn().param_ptr_mask = if (self.sema_info != null) ptr_mask else 0xFF;
        self.curFn().param_struct_mask = if (self.sema_info != null) struct_mask else 0;

        if (self.curFn().accel.is_extern) {
            // Body-less extern declaration: the IRFn carries only the
            // signature (params/tags above). Backends either resolve calls
            // against the host ABI (C11) or reject called externs; an
            // uncalled declaration compiles everywhere.
            self.popScope();
            return;
        }

        self.cur_block_idx = self.newBlock();
        if (self.ast.findContract(ast_idx)) |contract| {
            if (contract.pre_expr != 0) {
                const cond_v = self.genExpr(contract.pre_expr);
                const b_ok = self.newBlock();
                const b_trap = self.newBlock();
                self.emit(.{ .op = .cond_jump, .src1 = cond_v, .target_block = b_ok, .alt_block = b_trap });
                self.cur_block_idx = b_trap;
                self.emit(.{ .op = .unreachable_trap });
                self.cur_block_idx = b_ok;
            }
        }
        if (fn_node.child2 != 0) {
            self.genBlockRoot(fn_node.child2, false, true);
        }
        self.popScope();

        if (!self.blockTerminated(self.cur_block_idx)) {
            const zero = self.allocVreg();
            self.emit(.{ .op = .const_int, .dest = zero, .imm = 0 });
            self.emit(.{ .op = .ret, .src1 = zero });
        }
    }

    fn genBlockRoot(self: *IRGen, block_idx: u32, create_scope: bool, is_fn_root: bool) void {
        const block = self.ast.nodes[block_idx];
        if (block.kind != .block) return;
        if (create_scope) self.pushScope();
        var stmt = block.child0;
        while (stmt != 0) {
            if (self.blockTerminated(self.cur_block_idx)) break;
            const next = self.ast.stmt_chains[stmt];
            const is_last = (next == 0);
            const is_tail = is_fn_root and is_last and self.isTailReturnExpr(stmt);
            if (is_tail) {
                const v = self.genExpr(stmt);
                if (!self.blockTerminated(self.cur_block_idx)) {
                    self.emitDefersDownTo(1, true);
                    self.emit(.{ .op = .ret, .src1 = v });
                }
            } else {
                self.genStmt(stmt);
            }
            stmt = next;
        }
        if (create_scope) self.popScope();
    }

    fn isTailReturnExpr(self: *const IRGen, stmt: u32) bool {
        if (self.sema_info) |si| {
            return si.is_tail_expr[stmt];
        }
        const k = self.ast.nodes[stmt].kind;
        if (k == .call_expr) {
            const cname = self.nodeText(self.ast.nodes[stmt].child0);
            if (eql(cname, "printInt") or eql(cname, "print") or eql(cname, "println") or
                eql(cname, "exit") or eql(cname, "@exit") or eql(cname, "@print") or
                eql(cname, "@println") or eql(cname, "@array_push") or eql(cname, "@panic")) return false;
            return true;
        }
            return switch (k) {
            .int_literal, .float_literal, .identifier, .binary_expr, .unary_expr, .cast_expr, .field_access, .index_expr, .slice_expr, .ternary_expr, .match_expr, .deref, .addr_of, .struct_init, .method_call, .scoped_access, .array_lit, .tuple_lit, .closure_expr, .try_expr, .coalesce_expr, .comptime_expr, .list_comp, .map_lit, .spawn_expr, .interp_string => true,
            else => false,
        };
    }

    fn genStmt(self: *IRGen, idx: u32) void {
        if (idx == 0 or self.first_error != null) return;
        const node = self.ast.nodes[idx];
        switch (node.kind) {
            .block => self.genBlockRoot(idx, true, false),
            .unreachable_stmt => self.emit(.{ .op = .unreachable_trap }),
            .const_decl, .enum_decl, .type_alias, .struct_decl, .module_import, .module_decl, .trait_decl, .union_decl => {},
            .defer_stmt => {
                if (self.defer_count < self.defer_stmts.len) {
                    self.defer_stmts[self.defer_count] = node.child0;
                    self.defer_scopes[self.defer_count] = self.scope_depth;
                    self.defer_count += 1;
                }
            },
            .return_stmt => {
                var v = if (node.child0 != 0) self.genExpr(node.child0) else blk: {
                    const zero = self.allocVreg();
                    self.emit(.{ .op = .const_int, .dest = zero, .imm = 0 });
                    break :blk zero;
                };
                if (node.child0 != 0) {
                    const rty = if (self.sema_info) |si| si.node_types[node.child0] else sema_mod.SemaType.unknown;
                    if (rty == .fixed_array) {
                        // A fixed array value is a pointer into a stack
                        // alloca; returning it bare hands the caller a
                        // dangling frame pointer (the VM faults on the
                        // first read after the callee frame pops). Copy
                        // the aggregate to the heap, like struct_init
                        // values, so the returned pointer stays valid on
                        // every backend.
                        const bytes = rty.fixedTotalBytes();
                        if (bytes == 0) {
                            self.recordErrorAt(error.InvalidConstruct, node.source_id, node.line, node.col, "cannot return this fixed array: its element size is not statically known", .{});
                        } else {
                            const sz_v = self.constVregOf(@intCast(bytes));
                            var margs: [8]u16 = @splat(0);
                            margs[0] = sz_v;
                            const heap_v = self.allocVreg();
                            self.emit(.{ .op = .call_malloc, .dest = heap_v, .args = margs, .arg_count = 1, .struct_alloc = true });
                            const cv = self.constVregOf(@intCast(bytes));
                            var cargs: [8]u16 = @splat(0);
                            cargs[0] = heap_v;
                            cargs[1] = v;
                            cargs[2] = cv;
                            self.emit(.{ .op = .call_memcpy, .dest = heap_v, .args = cargs, .arg_count = 3 });
                            v = heap_v;
                        }
                    }
                }
                self.emitDefersDownTo(1, false);
                self.emit(.{ .op = .ret, .src1 = v });
            },
            .let_stmt => {
                if ((node.flags & 4) != 0 and node.child2 != 0) {
                    const tup_v = if (node.child0 != 0) self.genExpr(node.child0) else blk: {
                        const z = self.allocVreg();
                        self.emit(.{ .op = .const_int, .dest = z, .imm = 0 });
                        break :blk z;
                    };
                    const tup_slot = self.allocHiddenSlot();
                    self.emit(.{ .op = .store_local, .src1 = tup_v, .slot = tup_slot });
                    var id_n = if (self.ast.nodes[node.child2].kind == .tuple_pattern) self.ast.nodes[node.child2].child0 else node.child2;
                    var ti: u16 = 0;
                    while (id_n != 0) : ({
                        id_n = self.ast.nodes[id_n].child1;
                        ti += 1;
                    }) {
                        const vname = self.nodeText(id_n);
                        if (!eql(vname, "_")) {
                            const tv = self.allocVreg();
                            self.emit(.{ .op = .load_local, .dest = tv, .slot = tup_slot });
                            const fv = self.allocVreg();
                            self.emit(.{ .op = .field_access, .dest = fv, .src1 = tv, .field_offset = ti * 8 });
                            const vslot = self.defineLocal(vname);
                            self.emit(.{ .op = .store_local, .src1 = fv, .slot = vslot });
                        }
                    }
                    return;
                }
                const init_ty: sema_mod.SemaType = if (node.child0 != 0 and self.sema_info != null)
                    self.sema_info.?.node_types[node.child0]
                else
                    sema_mod.SemaType.unknown;
                const nested_ann = node.type_tag == .fixed_array and node.elem_type == .fixed_array;
                const nested_init = init_ty == .fixed_array and init_ty.fixed_array.elem == .fixed_array;
                const fixed_count: ?u32 = if (node.type_tag == .fixed_array) blk: {
                    var c: u64 = @max(node.extra, 1);
                    if (nested_ann) c *= @max(node.elem_extra, 1);
                    break :blk @intCast(@min(c, 1_000_000));
                } else if (init_ty == .fixed_array) blk: {
                    const ifa = init_ty.fixed_array;
                    var c: u64 = @max(ifa.len, 1);
                    if (ifa.elem == .fixed_array) c *= @max(ifa.elem_extra, 1);
                    break :blk @intCast(@min(c, 1_000_000));
                } else
                    null;

                if (fixed_count) |count| {
                    const init_is_splat = node.child0 != 0 and
                        self.ast.nodes[node.child0].kind == .call_expr and
                        eql(self.nodeText(self.ast.nodes[node.child0].child0), "@splat");
                    if (node.child0 == 0 or init_is_splat or (!nested_ann and !nested_init and self.ast.nodes[node.child0].kind == .array_lit)) {
                        const base_slot = self.allocMultiSlots(count);
                        const ptr_v = self.allocVreg();
                        self.emit(.{ .op = .alloca, .dest = ptr_v, .slot = base_slot, .imm = @intCast(count * 8) });
                        if (base_slot < self.curFn().local_addr_taken.len) {
                            self.curFn().local_addr_taken[base_slot] = true;
                        }
                        const elem_is_byte = blk2: {
                            if (nested_ann) break :blk2 node.elem_elem == .u8 or node.elem_elem == .i8;
                            if (nested_init) break :blk2 init_ty.fixed_array.elem_elem == .u8 or init_ty.fixed_array.elem_elem == .i8;
                            break :blk2 node.elem_type == .u8 or node.elem_type == .i8;
                        };
                        if (init_is_splat) {
                            // @splat(v) takes its length from the annotation.
                            const splat_call = self.ast.nodes[node.child0];
                            const vnode = self.ast.nodes[splat_call.child2].child0;
                            if (nested_ann or nested_init) {
                                const cols: u32 = if (nested_ann) node.elem_extra else init_ty.fixed_array.elem_extra;
                                const rows: u32 = if (cols > 0) count / cols else 0;
                                if (self.ast.nodes[vnode].kind == .array_lit) {
                                    var r: u32 = 0;
                                    while (r < rows) : (r += 1) self.fillRowFromLiteral(ptr_v, vnode, r * cols, cols, elem_is_byte);
                                } else {
                                    const src = self.genExpr(vnode);
                                    var r: u32 = 0;
                                    while (r < rows) : (r += 1) {
                                        const dst = self.emitSlotAddr(ptr_v, @as(i64, @intCast(r * cols)) * 8);
                                        self.emitCopySlots(dst, src, cols, elem_is_byte);
                                    }
                                }
                            } else {
                                const fill_v = self.genExpr(vnode);
                                self.emitFixedArrayFill(ptr_v, count, fill_v, 0, elem_is_byte);
                            }
                        } else if (node.child0 != 0) {
                            const init_node = self.ast.nodes[node.child0];
                            if ((init_node.flags & 1) != 0) {
                                const fill_v = self.genExpr(init_node.child0);
                                self.emitFixedArrayFill(ptr_v, count, fill_v, 0, elem_is_byte);
                            } else {
                                var elem = init_node.child0;
                                var off_bytes: i64 = 0;
                                var filled: u32 = 0;
                                const max_bytes: i64 = @as(i64, count) * 8;
                                while (elem != 0 and off_bytes < max_bytes) : (elem = self.ast.nodes[elem].child1) {
                                    const ev = self.genExpr(self.ast.nodes[elem].child0);
                                    const ep = if (off_bytes == 0) ptr_v else blk: {
                                        const ov = self.allocVreg();
                                        self.emit(.{ .op = .const_int, .dest = ov, .imm = off_bytes });
                                        const p = self.allocVreg();
                                        self.emit(.{ .op = .add, .dest = p, .src1 = ptr_v, .src2 = ov });
                                        break :blk p;
                                    };
                                    if (elem_is_byte) {
                                        var wa: [8]u16 = @splat(0);
                                        wa[0] = ep;
                                        wa[1] = ev;
                                        self.emit(.{ .op = .call_write_byte, .args = wa, .arg_count = 2 });
                                    } else {
                                        self.emit(.{ .op = .deref_store, .src1 = ep, .src2 = ev });
                                    }
                                    off_bytes += if (elem_is_byte) 1 else 8;
                                    filled += 1;
                                }
                                if (filled < count) {
                                    const zero_v = self.allocVreg();
                                    self.emit(.{ .op = .const_int, .dest = zero_v, .imm = 0 });
                                    self.emitFixedArrayFill(ptr_v, count, zero_v, filled, elem_is_byte);
                                }
                            }
                        } else {
                            const zero_v = self.allocVreg();
                            self.emit(.{ .op = .const_int, .dest = zero_v, .imm = 0 });
                            self.emitFixedArrayFill(ptr_v, count, zero_v, 0, elem_is_byte);
                        }
                        const var_slot = self.defineLocal(self.nodeText(idx));
                        self.emit(.{ .op = .store_local, .src1 = ptr_v, .slot = var_slot });
                    } else {
                        const init_v = self.genExpr(node.child0);
                        const slot = self.defineLocal(self.nodeText(idx));
                        self.emit(.{ .op = .store_local, .src1 = init_v, .slot = slot });
                    }
                } else {
                    const init_v = if (node.child0 != 0)
                        self.genExpr(node.child0)
                    else blk: {
                        const z = self.allocVreg();
                        self.emit(.{ .op = .const_int, .dest = z, .imm = 0 });
                        break :blk z;
                    };
                    const slot = self.defineLocal(self.nodeText(idx));
                    self.emit(.{ .op = .store_local, .src1 = init_v, .slot = slot });
                }
            },
            .assign_stmt => self.genAssign(idx),
            .if_stmt => self.genIf(idx),
            .while_stmt => self.genWhile(idx),
            .for_stmt => self.genFor(idx),
            .break_stmt => {
                if (self.loop_depth == 0) {
                    self.recordErrorAt(error.InvalidConstruct, node.source_id, node.line, node.col, "break outside loop", .{});
                    return;
                }
                const target = self.resolveLoopTarget(idx, node) orelse return;
                const ldepth = self.loop_scope_depths[target];
                self.emitDefersDownTo(ldepth + 1, false);
                self.emit(.{ .op = .jump, .target_block = self.loop_break[target] });
            },
            .continue_stmt => {
                if (self.loop_depth == 0) {
                    self.recordErrorAt(error.InvalidConstruct, node.source_id, node.line, node.col, "continue outside loop", .{});
                    return;
                }
                const target = self.resolveLoopTarget(idx, node) orelse return;
                const ldepth = self.loop_scope_depths[target];
                self.emitDefersDownTo(ldepth + 1, false);
                self.emit(.{ .op = .jump, .target_block = self.loop_continue[target] });
            },
            .expr_stmt => {
                if (node.child0 != 0) _ = self.genExpr(node.child0);
            },
            else => {
                _ = self.genExpr(idx);
            },
        }
    }

    fn emitFixedArrayFill(self: *IRGen, ptr_v: u16, count: u32, fill_v: u16, start_idx: u32, is_byte: bool) void {
        if (start_idx >= count) return;
        const rem = count - start_idx;
        if (rem <= 8) {
            var k: u32 = start_idx;
            while (k < count) : (k += 1) {
                const off_bytes: i64 = if (is_byte) @as(i64, k) else @as(i64, k) * 8;
                const ep = if (off_bytes == 0) ptr_v else blk: {
                    const ov = self.allocVreg();
                    self.emit(.{ .op = .const_int, .dest = ov, .imm = off_bytes });
                    const p = self.allocVreg();
                    self.emit(.{ .op = .add, .dest = p, .src1 = ptr_v, .src2 = ov });
                    break :blk p;
                };
                if (is_byte) {
                    var wa: [8]u16 = @splat(0);
                    wa[0] = ep;
                    wa[1] = fill_v;
                    self.emit(.{ .op = .call_write_byte, .args = wa, .arg_count = 2 });
                } else {
                    self.emit(.{ .op = .deref_store, .src1 = ep, .src2 = fill_v });
                }
            }
            return;
        }
        const ptr_slot = self.allocHiddenSlot();
        self.emit(.{ .op = .store_local, .src1 = ptr_v, .slot = ptr_slot });
        const fill_slot = self.allocHiddenSlot();
        self.emit(.{ .op = .store_local, .src1 = fill_v, .slot = fill_slot });
        const idx_slot = self.allocHiddenSlot();
        const init_v = self.allocVreg();
        self.emit(.{ .op = .const_int, .dest = init_v, .imm = @intCast(start_idx) });
        self.emit(.{ .op = .store_local, .src1 = init_v, .slot = idx_slot });

        const cond_blk = self.newBlock();
        const body_blk = self.newBlock();
        const done_blk = self.newBlock();
        self.emit(.{ .op = .jump, .target_block = cond_blk });

        self.cur_block_idx = cond_blk;
        const cur_i = self.allocVreg();
        self.emit(.{ .op = .load_local, .dest = cur_i, .slot = idx_slot });
        const lim_v = self.allocVreg();
        self.emit(.{ .op = .const_int, .dest = lim_v, .imm = @intCast(count) });
        const cmp_v = self.allocVreg();
        self.emit(.{ .op = .cmp_lt, .dest = cmp_v, .src1 = cur_i, .src2 = lim_v });
        self.emit(.{ .op = .cond_jump, .src1 = cmp_v, .target_block = body_blk, .alt_block = done_blk });

        self.cur_block_idx = body_blk;
        const bi = self.allocVreg();
        self.emit(.{ .op = .load_local, .dest = bi, .slot = idx_slot });
        var byte_off: u16 = 0;
        if (is_byte) {
            byte_off = bi;
        } else {
            const three = self.allocVreg();
            self.emit(.{ .op = .const_int, .dest = three, .imm = 3 });
            const shifted = self.allocVreg();
            self.emit(.{ .op = .shl, .dest = shifted, .src1 = bi, .src2 = three });
            byte_off = shifted;
        }
        const bp = self.allocVreg();
        self.emit(.{ .op = .load_local, .dest = bp, .slot = ptr_slot });
        const ep = self.allocVreg();
        self.emit(.{ .op = .add, .dest = ep, .src1 = bp, .src2 = byte_off });
        const fv = self.allocVreg();
        self.emit(.{ .op = .load_local, .dest = fv, .slot = fill_slot });
        if (is_byte) {
            var wa: [8]u16 = @splat(0);
            wa[0] = ep;
            wa[1] = fv;
            self.emit(.{ .op = .call_write_byte, .args = wa, .arg_count = 2 });
        } else {
            self.emit(.{ .op = .deref_store, .src1 = ep, .src2 = fv });
        }
        const one = self.allocVreg();
        self.emit(.{ .op = .const_int, .dest = one, .imm = 1 });
        const ni = self.allocVreg();
        self.emit(.{ .op = .add, .dest = ni, .src1 = bi, .src2 = one });
        self.emit(.{ .op = .store_local, .src1 = ni, .slot = idx_slot });
        self.emit(.{ .op = .jump, .target_block = cond_blk });

        self.cur_block_idx = done_blk;
    }

    fn applyCompoundOp(self: *IRGen, op: TokenKind, old_v: u16, rhs_v: u16, is_uns: bool, is_flt: bool) u16 {
        if (op == .star_star_eq) return self.genPower(old_v, rhs_v);
        const ir_op: IROp = if (is_flt) switch (op) {
            .plus_eq => .fadd,
            .minus_eq => .fsub,
            .star_eq => .fmul,
            .slash_eq => .fdiv,
            else => return rhs_v,
        } else switch (op) {
            .plus_eq => .add,
            .minus_eq => .sub,
            .star_eq => .mul,
            .slash_eq => if (is_uns) .udiv else .div,
            .percent_eq => if (is_uns) .umod else .mod,
            .amp_eq => .bit_and,
            .pipe_eq => .bit_or,
            .caret_eq => .bit_xor,
            .lshift_eq => .shl,
            .rshift_eq => if (is_uns) .ushr else .shr,
            else => return rhs_v,
        };
        const res = self.allocVreg();
        self.emit(.{ .op = ir_op, .dest = res, .src1 = old_v, .src2 = rhs_v });
        return res;
    }

    /// Address of `base + byte_off` (base itself when off == 0).
    fn emitSlotAddr(self: *IRGen, base: u16, byte_off: i64) u16 {
        if (byte_off == 0) return base;
        const ov = self.allocVreg();
        self.emit(.{ .op = .const_int, .dest = ov, .imm = byte_off });
        const p = self.allocVreg();
        self.emit(.{ .op = .add, .dest = p, .src1 = base, .src2 = ov });
        return p;
    }

    fn emitSlotStore(self: *IRGen, base: u16, byte_off: i64, val: u16, is_byte: bool) void {
        const ep = self.emitSlotAddr(base, byte_off);
        if (is_byte) {
            var wa: [8]u16 = @splat(0);
            wa[0] = ep;
            wa[1] = val;
            self.emit(.{ .op = .call_write_byte, .args = wa, .arg_count = 2 });
        } else {
            self.emit(.{ .op = .deref_store, .src1 = ep, .src2 = val });
        }
    }

    /// Copy `slots` consecutive slots (8-byte each, or single bytes when
    /// is_byte) from src to dst. Used for nested fixed-array rows, whose
    /// storage lives inline in the outer aggregate.
    fn emitCopySlots(self: *IRGen, dst: u16, src: u16, slots: u32, is_byte: bool) void {
        if (slots == 0) return;
        const step: i64 = if (is_byte) 1 else 8;
        if (slots <= 8) {
            var k: u32 = 0;
            while (k < slots) : (k += 1) {
                const off = @as(i64, @intCast(k)) * step;
                const sp = self.emitSlotAddr(src, off);
                const dp = self.emitSlotAddr(dst, off);
                const v = self.allocVreg();
                if (is_byte) {
                    var ra: [8]u16 = @splat(0);
                    ra[0] = sp;
                    self.emit(.{ .op = .call_read_byte, .dest = v, .args = ra, .arg_count = 1 });
                    var wa: [8]u16 = @splat(0);
                    wa[0] = dp;
                    wa[1] = v;
                    self.emit(.{ .op = .call_write_byte, .args = wa, .arg_count = 2 });
                } else {
                    self.emit(.{ .op = .deref_load, .dest = v, .src1 = sp });
                    self.emit(.{ .op = .deref_store, .src1 = dp, .src2 = v });
                }
            }
            return;
        }
        const dst_slot = self.allocHiddenSlot();
        self.emit(.{ .op = .store_local, .src1 = dst, .slot = dst_slot });
        const src_slot = self.allocHiddenSlot();
        self.emit(.{ .op = .store_local, .src1 = src, .slot = src_slot });
        const idx_slot = self.allocHiddenSlot();
        const zero_v = self.constVregOf(0);
        self.emit(.{ .op = .store_local, .src1 = zero_v, .slot = idx_slot });

        const cond_blk = self.newBlock();
        const body_blk = self.newBlock();
        const done_blk = self.newBlock();
        self.emit(.{ .op = .jump, .target_block = cond_blk });

        self.cur_block_idx = cond_blk;
        const cur_i = self.allocVreg();
        self.emit(.{ .op = .load_local, .dest = cur_i, .slot = idx_slot });
        const lim_v = self.constVregOf(@intCast(slots));
        const cmp_v = self.allocVreg();
        self.emit(.{ .op = .cmp_lt, .dest = cmp_v, .src1 = cur_i, .src2 = lim_v });
        self.emit(.{ .op = .cond_jump, .src1 = cmp_v, .target_block = body_blk, .alt_block = done_blk });

        self.cur_block_idx = body_blk;
        const bi = self.allocVreg();
        self.emit(.{ .op = .load_local, .dest = bi, .slot = idx_slot });
        const step_v = self.constVregOf(step);
        const off_v = self.allocVreg();
        self.emit(.{ .op = .mul, .dest = off_v, .src1 = bi, .src2 = step_v });
        const src_l = self.allocVreg();
        self.emit(.{ .op = .load_local, .dest = src_l, .slot = src_slot });
        const sp = self.allocVreg();
        self.emit(.{ .op = .add, .dest = sp, .src1 = src_l, .src2 = off_v });
        const dst_l = self.allocVreg();
        self.emit(.{ .op = .load_local, .dest = dst_l, .slot = dst_slot });
        const dp = self.allocVreg();
        self.emit(.{ .op = .add, .dest = dp, .src1 = dst_l, .src2 = off_v });
        const v = self.allocVreg();
        if (is_byte) {
            var ra: [8]u16 = @splat(0);
            ra[0] = sp;
            self.emit(.{ .op = .call_read_byte, .dest = v, .args = ra, .arg_count = 1 });
            var wa: [8]u16 = @splat(0);
            wa[0] = dp;
            wa[1] = v;
            self.emit(.{ .op = .call_write_byte, .args = wa, .arg_count = 2 });
        } else {
            self.emit(.{ .op = .deref_load, .dest = v, .src1 = sp });
            self.emit(.{ .op = .deref_store, .src1 = dp, .src2 = v });
        }
        const one_v = self.constVregOf(1);
        const next_i = self.allocVreg();
        self.emit(.{ .op = .add, .dest = next_i, .src1 = bi, .src2 = one_v });
        self.emit(.{ .op = .store_local, .src1 = next_i, .slot = idx_slot });
        self.emit(.{ .op = .jump, .target_block = cond_blk });

        self.cur_block_idx = done_blk;
    }

    /// Fill `cols` slots starting at `start_slot` from a row literal node
    /// (repeat `[v; n]` or element list). Missing elements zero-fill.
    fn fillRowFromLiteral(self: *IRGen, ptr_v: u16, row_idx: u32, start_slot: u32, cols: u32, is_byte: bool) void {
        const rn = self.ast.nodes[row_idx];
        const step: i64 = if (is_byte) 1 else 8;
        if ((rn.flags & 1) != 0) {
            const v = self.genExpr(rn.child0);
            self.emitFixedArrayFill(ptr_v, start_slot + cols, v, start_slot, is_byte);
            return;
        }
        var elem = rn.child0;
        var c: u32 = 0;
        while (elem != 0 and c < cols) : (elem = self.ast.nodes[elem].child1) {
            const ev = self.genExpr(self.ast.nodes[elem].child0);
            self.emitSlotStore(ptr_v, @as(i64, @intCast(start_slot + c)) * step, ev, is_byte);
            c += 1;
        }
        if (c < cols) {
            const zero_v = self.constVregOf(0);
            self.emitFixedArrayFill(ptr_v, start_slot + cols, zero_v, start_slot + c, is_byte);
        }
    }

    /// Materialize a fixed-array literal whose sema type is .fixed_array
    /// (nested `[[...], ...]` forms and repeat forms) into a fresh alloca
    /// and return its pointer. Rows are stored inline (cols slots each),
    /// never as dynamic-array handles.
    fn genFixedArrayLiteral(self: *IRGen, idx: u32, ty: sema_mod.SemaType) u16 {
        const node = self.ast.nodes[idx];
        if (ty != .fixed_array) return 0;
        const fa = ty.fixed_array;
        const nested = fa.elem == .fixed_array;
        var slots_per: u64 = 1;
        if (nested) {
            if (!ty.nestedElemKnown()) {
                self.recordErrorAt(error.InvalidConstruct, node.source_id, node.line, node.col, "nested fixed array element size is unknown (inner length lost); bind the row to a typed local first", .{});
                return 0;
            }
            slots_per = fa.elem_extra;
        }
        const total64 = @as(u64, fa.len) * slots_per;
        if (total64 == 0 or total64 > 1_000_000) {
            self.recordErrorAt(error.InvalidConstruct, node.source_id, node.line, node.col, "fixed array literal of {d} slots is out of supported range", .{total64});
            return 0;
        }
        const total_slots: u32 = @intCast(total64);
        const base_slot = self.allocMultiSlots(total_slots);
        const ptr_v = self.allocVreg();
        self.emit(.{ .op = .alloca, .dest = ptr_v, .slot = base_slot, .imm = @intCast(total64 * 8) });
        if (base_slot < self.curFn().local_addr_taken.len) {
            self.curFn().local_addr_taken[base_slot] = true;
        }
        const elem_tag = if (nested) fa.elem_elem else fa.elem;
        const is_byte = elem_tag == .u8 or elem_tag == .i8;
        const step: i64 = if (is_byte) 1 else 8;
        if ((node.flags & 1) != 0) {
            // Repeat [v; N]
            if (nested) {
                if (self.ast.nodes[node.child0].kind == .array_lit) {
                    var r: u32 = 0;
                    while (r < fa.len) : (r += 1) {
                        self.fillRowFromLiteral(ptr_v, node.child0, @intCast(@as(u64, r) * slots_per), @intCast(slots_per), is_byte);
                    }
                } else {
                    const src = self.genExpr(node.child0);
                    var r: u32 = 0;
                    while (r < fa.len) : (r += 1) {
                        const dst = self.emitSlotAddr(ptr_v, @as(i64, @intCast(@as(u64, r) * slots_per)) * 8);
                        self.emitCopySlots(dst, src, @intCast(slots_per), is_byte);
                    }
                }
            } else {
                const fill_v = self.genExpr(node.child0);
                self.emitFixedArrayFill(ptr_v, total_slots, fill_v, 0, is_byte);
            }
            return ptr_v;
        }
        var elem = node.child0;
        var ordinal: u32 = 0;
        while (elem != 0) : (elem = self.ast.nodes[elem].child1) {
            if (ordinal >= fa.len) break;
            const e = self.ast.nodes[elem].child0;
            if (nested) {
                if (self.ast.nodes[e].kind == .array_lit) {
                    self.fillRowFromLiteral(ptr_v, e, @intCast(@as(u64, ordinal) * slots_per), @intCast(slots_per), is_byte);
                } else {
                    const src = self.genExpr(e);
                    const dst = self.emitSlotAddr(ptr_v, @as(i64, @intCast(@as(u64, ordinal) * slots_per)) * 8);
                    self.emitCopySlots(dst, src, @intCast(slots_per), is_byte);
                }
            } else {
                const ev = self.genExpr(e);
                self.emitSlotStore(ptr_v, @as(i64, ordinal) * step, ev, is_byte);
            }
            ordinal += 1;
        }
        if (ordinal < fa.len) {
            const zero_v = self.constVregOf(0);
            self.emitFixedArrayFill(ptr_v, total_slots, zero_v, @intCast(@as(u64, ordinal) * slots_per), is_byte);
        }
        return ptr_v;
    }

    fn isContiguousIndexed(self: *const IRGen, index_node_idx: u32) bool {
        if (self.sema_info) |si| {
            const base_idx = self.ast.nodes[index_node_idx].child0;
            const bt = si.node_types[base_idx];
            return bt == .fixed_array or bt == .ptr or bt == .ptr_struct or bt == .ptr_float or bt == .ptr_byte;
        }
        return false;
    }

    fn isByteIndexed(self: *const IRGen, index_node_idx: u32) bool {
        if (self.sema_info) |si| {
            const base_idx = self.ast.nodes[index_node_idx].child0;
            const bt = si.node_types[base_idx];
            if (bt == .ptr_byte) return true;
            if (bt == .fixed_array and (bt.fixed_array.elem == .u8 or bt.fixed_array.elem == .i8)) return true;
            const elem_ty = si.node_types[index_node_idx];
            if (elem_ty.isInt() and elem_ty.int.bits == 8) return true;
        }
        return false;
    }

    /// log2 of the byte width the caller scales an index by, as `emitFixedArray
    /// BoundsCheck` needs it: 3 for the 8-byte elements, 2 for 4-byte, 0 for a
    /// byte-sized element or an element whose width is not statically known
    /// (which keeps the conservative old bound).
    fn elemByteShift(self: *const IRGen, t: sema_mod.SemaType) ?u32 {
        _ = self;
        return switch (t) {
            .float => |b| if (b == 64) 3 else if (b == 32) 2 else null,
            .int => |iv| if (iv.bits == 64) 3 else if (iv.bits == 32) 2 else if (iv.bits == 8) 0 else null,
            .ptr, .ptr_struct, .ptr_float => 3,
            .bool => 0,
            else => null,
        };
    }

    /// A vreg holding `2^61 >> shift`: the first element index whose byte
    /// offset for a `1 << shift`-byte element would leave the addressable range.
    fn heapElemLimitVreg(self: *IRGen, shift: u32) u16 {
        const v = self.allocVreg();
        self.emit(.{ .op = .const_int, .dest = v, .imm = @as(i64, 1) << @intCast(61 - shift) });
        return v;
    }

    fn emitFixedArrayBoundsCheck(self: *IRGen, index_node_idx: u32, idx_v: u16) void {
        const si = self.sema_info orelse return;
        const base_idx = self.ast.nodes[index_node_idx].child0;
        const bt = si.node_types[base_idx];
        const idx_node_idx = self.ast.nodes[index_node_idx].child1;
        if (bt != .fixed_array) {
            if (idx_node_idx != 0 and idx_node_idx < self.ast.count) {
                const inode = self.ast.nodes[idx_node_idx];
                if (inode.kind == .int_literal and inode.int_val >= -(1 << 30) and inode.int_val <= (1 << 30)) return;
            }
            // The index-magnitude guard. It no longer branches here: the guard
            // is recorded on the index vreg and emitted inline at the point of
            // use (see `emitPtrIndexGuard`), because a `cond_jump ? body :
            // trap` splits the loop body into one basic block per array access
            // and every live SSA value then has to be stored across the split.
            //
            // Soundness is unchanged: the byte offset the caller forms is
            // `idx << shift`, and the check still traps when the shifted index
            // leaves the addressable range, exactly as before.
            if (idx_node_idx != 0 and idx_node_idx < self.ast.count) {
                const eshift = self.elemByteShift(si.node_types[idx_node_idx]) orelse 0;
                if (idx_v < self.idx_guard_shift.len) self.idx_guard_shift[idx_v] = @intCast(eshift + 1);
            }
            return;
        }
        const fa_len: u32 = bt.fixed_array.len;
        if (idx_node_idx != 0 and idx_node_idx < self.ast.count) {
            const inode = self.ast.nodes[idx_node_idx];
            if (inode.kind == .int_literal and inode.int_val >= 0 and inode.int_val < @as(i64, @intCast(fa_len))) {
                return; // Proven in-bounds at compile time
            }
        }
        // A fixed array carries its length, so the check is exact and needs no
        // branch either: emitted inline at the access (see `emitPtrIndexGuard`).
        if (idx_v < self.idx_guard_len.len) self.idx_guard_len[idx_v] = @intCast(fa_len + 1);
        return;
    }

    fn genAssign(self: *IRGen, idx: u32) void {
        const node = self.ast.nodes[idx];
        const op: TokenKind = @fromBackingInt(@intCast(node.op));
        const is_flt = if (self.sema_info) |si| si.is_float_op[idx] else false;
        const is_uns_stmt = if (self.sema_info) |si| si.is_unsigned_op[idx] else false;
        if (node.text_len > 0) {
            const name = self.nodeText(idx);
            const slot = self.findSlot(name) orelse {
                self.recordErrorAt(error.UndefinedVariable, node.source_id, node.line, node.col, "undefined variable '{s}'", .{name});
                return;
            };
            const rhs_v = self.genExpr(node.child0);
            const is_uns = is_uns_stmt or (if (self.sema_info) |si| si.node_types[node.child0].isUnsigned() else false);
            const val_v = if (op == .assign) rhs_v else blk: {
                const old_v = self.allocVreg();
                self.emit(.{ .op = .load_local, .dest = old_v, .slot = slot });
                break :blk self.applyCompoundOp(op, old_v, rhs_v, is_uns, is_flt);
            };
            self.emit(.{ .op = .store_local, .src1 = val_v, .slot = slot });
            return;
        }

        const lhs_idx = node.child0;
        const lhs = self.ast.nodes[lhs_idx];
        switch (lhs.kind) {
            .deref => {
                const ptr_v = self.genExpr(lhs.child0);
                const rhs_v = self.genExpr(node.child1);
                const val_v = if (op == .assign) rhs_v else blk: {
                    const old_v = self.allocVreg();
                    self.emit(.{ .op = .deref_load, .dest = old_v, .src1 = ptr_v });
                    break :blk self.applyCompoundOp(op, old_v, rhs_v, is_uns_stmt, is_flt);
                };
                self.emit(.{ .op = .deref_store, .src1 = ptr_v, .src2 = val_v });
            },
            .field_access => {
                const base_v = self.genExpr(lhs.child0);
                const off: u16 = @intCast(self.resolveFieldOffset(lhs_idx));
                const rhs_v = self.genExpr(node.child1);
                const val_v = if (op == .assign) rhs_v else blk: {
                    const old_v = self.allocVreg();
                    self.emit(.{ .op = .field_access, .dest = old_v, .src1 = base_v, .field_offset = off });
                    break :blk self.applyCompoundOp(op, old_v, rhs_v, is_uns_stmt, is_flt);
                };
                self.emit(.{ .op = .field_store, .src1 = base_v, .src2 = val_v, .field_offset = off });
            },
            .index_expr => {
                const arr_v = self.genExpr(lhs.child0);
                const idx_v = self.genExpr(lhs.child1);
                const row_assign = if (self.sema_info) |si| si.node_types[lhs_idx] == .fixed_array else false;
                const rhs_v = if (row_assign) @as(u16, 0) else self.genExpr(node.child1);
                const is_map = if (self.sema_info) |si| si.node_types[lhs.child0] == .map_t else false;
                if (is_map) {
                    const val_v = if (op == .assign) rhs_v else blk: {
                        const old_v = self.allocVreg();
                        var gargs: [8]u16 = @splat(0);
                        gargs[0] = arr_v;
                        gargs[1] = idx_v;
                        self.emit(.{ .op = .call_map_get, .dest = old_v, .args = gargs, .arg_count = 2 });
                        break :blk self.applyCompoundOp(op, old_v, rhs_v, is_uns_stmt, is_flt);
                    };
                    var sargs: [8]u16 = @splat(0);
                    sargs[0] = arr_v;
                    sargs[1] = idx_v;
                    sargs[2] = val_v;
                    self.emit(.{ .op = .call_map_set, .dest = 0, .args = sargs, .arg_count = 3 });
                } else if (row_assign) {
                    // Whole-row assignment `m[i] = row`: copy the row's
                    // slots inline into the outer aggregate. Compound ops
                    // on a row are rejected (the rhs is not evaluated as a
                    // scalar here).
                    if (op != .assign) {
                        self.recordErrorAt(error.InvalidConstruct, node.source_id, node.line, node.col, "compound assignment to a nested fixed-array row is not supported; assign a whole row", .{});
                    }
                    self.emitFixedArrayBoundsCheck(lhs_idx, idx_v);
                    const base_lty = self.sema_info.?.node_types[lhs.child0];
                    const lty = self.sema_info.?.node_types[lhs_idx];
                    const cols = base_lty.fixed_array.elem_extra;
                    const stride = self.sema_info.?.node_types[lhs.child0].fixedElemBytes();
                    if (stride == 0 or cols == 0) {
                        self.recordErrorAt(error.InvalidConstruct, lhs.source_id, lhs.line, lhs.col, "nested fixed array element size is unknown (inner length lost); bind the row to a typed local first", .{});
                    } else {
                        const sv = self.constVregOf(@intCast(stride));
                        const off = self.allocVreg();
                        self.emit(.{ .op = .mul, .dest = off, .src1 = idx_v, .src2 = sv });
                        const elem_ptr = self.allocVreg();
                        self.emit(.{ .op = .add, .dest = elem_ptr, .src1 = arr_v, .src2 = off });
                        const e_is_byte = lty.fixed_array.elem_elem == .u8 or lty.fixed_array.elem_elem == .i8;
                        if (self.ast.nodes[node.child1].kind == .array_lit) {
                            self.fillRowFromLiteral(elem_ptr, node.child1, 0, cols, e_is_byte);
                        } else {
                            const src = self.genExpr(node.child1);
                            self.emitCopySlots(elem_ptr, src, cols, e_is_byte);
                        }
                    }
                } else if (self.isContiguousIndexed(lhs_idx)) {
                    self.emitFixedArrayBoundsCheck(lhs_idx, idx_v);
                    self.emitPtrIndexGuard(idx_v, 1);
                    const is_byte = self.isByteIndexed(lhs_idx);
                    const elem_ptr = if (is_byte) blk: {
                        const ep = self.allocVreg();
                        self.emit(.{ .op = .add, .dest = ep, .src1 = arr_v, .src2 = idx_v });
                        break :blk ep;
                    } else blk: {
                        const three = self.allocVreg();
                        self.emit(.{ .op = .const_int, .dest = three, .imm = 3 });
                        const off = self.allocVreg();
                        self.emit(.{ .op = .shl, .dest = off, .src1 = idx_v, .src2 = three });
                        const ep = self.allocVreg();
                        self.emit(.{ .op = .add, .dest = ep, .src1 = arr_v, .src2 = off });
                        break :blk ep;
                    };
                    const val_v = if (op == .assign) rhs_v else blk: {
                        const old_v = self.allocVreg();
                        if (is_byte) {
                            var rargs: [8]u16 = @splat(0);
                            rargs[0] = elem_ptr;
                            self.emit(.{ .op = .call_read_byte, .dest = old_v, .args = rargs, .arg_count = 1 });
                        } else {
                            self.emit(.{ .op = .deref_load, .dest = old_v, .src1 = elem_ptr });
                        }
                        break :blk self.applyCompoundOp(op, old_v, rhs_v, is_uns_stmt, is_flt);
                    };
                    if (is_byte) {
                        var wargs: [8]u16 = @splat(0);
                        wargs[0] = elem_ptr;
                        wargs[1] = val_v;
                        self.emit(.{ .op = .call_write_byte, .dest = 0, .args = wargs, .arg_count = 2 });
                    } else {
                        self.emit(.{ .op = .deref_store, .src1 = elem_ptr, .src2 = val_v });
                    }
                } else {
                    const val_v = if (op == .assign) rhs_v else blk: {
                        const old_v = self.allocVreg();
                        var gargs: [8]u16 = @splat(0);
                        gargs[0] = arr_v;
                        gargs[1] = idx_v;
                        self.emit(.{ .op = .call_array_get, .dest = old_v, .args = gargs, .arg_count = 2 });
                        break :blk self.applyCompoundOp(op, old_v, rhs_v, false, is_flt);
                    };
                    var sargs: [8]u16 = @splat(0);
                    sargs[0] = arr_v;
                    sargs[1] = idx_v;
                    sargs[2] = val_v;
                    self.emit(.{ .op = .call_array_set, .dest = 0, .args = sargs, .arg_count = 3 });
                }
            },
            else => {
                self.recordErrorAt(error.InvalidConstruct, node.source_id, node.line, node.col, "invalid assignment target", .{});
            },
        }
    }

    fn genIf(self: *IRGen, idx: u32) void {
        const node = self.ast.nodes[idx];
        const cond_v = self.genExpr(node.child0);
        const then_blk = self.newBlock();
        if (node.child2 == 0) {
            const end_blk = self.newBlock();
            self.emit(.{ .op = .cond_jump, .src1 = cond_v, .target_block = then_blk, .alt_block = end_blk });

            self.cur_block_idx = then_blk;
            self.genStmt(node.child1);
            if (!self.blockTerminated(self.cur_block_idx)) {
                self.emit(.{ .op = .jump, .target_block = end_blk });
            }
            self.cur_block_idx = end_blk;
        } else {
            const else_blk = self.newBlock();
            const end_blk = self.newBlock();
            self.emit(.{ .op = .cond_jump, .src1 = cond_v, .target_block = then_blk, .alt_block = else_blk });

            self.cur_block_idx = then_blk;
            self.genStmt(node.child1);
            if (!self.blockTerminated(self.cur_block_idx)) {
                self.emit(.{ .op = .jump, .target_block = end_blk });
            }

            self.cur_block_idx = else_blk;
            self.genStmt(node.child2);
            if (!self.blockTerminated(self.cur_block_idx)) {
                self.emit(.{ .op = .jump, .target_block = end_blk });
            }

            self.cur_block_idx = end_blk;
        }
    }

    fn genBlockValue(self: *IRGen, block_idx: u32) u16 {
        const block = self.ast.nodes[block_idx];
        if (block.kind != .block) return self.genExpr(block_idx);
        self.pushScope();
        var stmt = block.child0;
        var out_v: u16 = 0;
        while (stmt != 0) {
            if (self.blockTerminated(self.cur_block_idx)) break;
            const next = self.ast.stmt_chains[stmt];
            if (next == 0 and self.isTailReturnExpr(stmt)) {
                out_v = self.genExpr(stmt);
            } else {
                self.genStmt(stmt);
            }
            stmt = next;
        }
        self.popScope();
        if (out_v == 0 and !self.blockTerminated(self.cur_block_idx)) {
            out_v = self.allocVreg();
            self.emit(.{ .op = .const_int, .dest = out_v, .imm = 0 });
        }
        return out_v;
    }

    fn genIfExpr(self: *IRGen, idx: u32) u16 {
        const node = self.ast.nodes[idx];
        const res_slot = self.allocHiddenSlot();
        const cond_v = self.genExpr(node.child0);
        const then_blk = self.newBlock();
        const else_blk = self.newBlock();
        const merge_blk = self.newBlock();

        self.emit(.{ .op = .cond_jump, .src1 = cond_v, .target_block = then_blk, .alt_block = else_blk });

        self.cur_block_idx = then_blk;
        const tv = self.genBlockValue(node.child1);
        if (!self.blockTerminated(self.cur_block_idx)) {
            self.emit(.{ .op = .store_local, .src1 = tv, .slot = res_slot });
            self.emit(.{ .op = .jump, .target_block = merge_blk });
        }

        self.cur_block_idx = else_blk;
        if (node.child2 != 0) {
            const ev = if (self.ast.nodes[node.child2].kind == .if_stmt)
                self.genIfExpr(node.child2)
            else
                self.genBlockValue(node.child2);
            if (!self.blockTerminated(self.cur_block_idx)) {
                self.emit(.{ .op = .store_local, .src1 = ev, .slot = res_slot });
                self.emit(.{ .op = .jump, .target_block = merge_blk });
            }
        } else {
            const zv = self.allocVreg();
            self.emit(.{ .op = .const_int, .dest = zv, .imm = 0 });
            self.emit(.{ .op = .store_local, .src1 = zv, .slot = res_slot });
            self.emit(.{ .op = .jump, .target_block = merge_blk });
        }

        self.cur_block_idx = merge_blk;
        const rv = self.allocVreg();
        self.emit(.{ .op = .load_local, .dest = rv, .slot = res_slot });
        return rv;
    }

    fn genWhile(self: *IRGen, idx: u32) void {
        const node = self.ast.nodes[idx];
        const cond_blk = self.newBlock();
        const body_blk = self.newBlock();
        const after_blk = self.newBlock();

        self.emit(.{ .op = .jump, .target_block = cond_blk });

        self.cur_block_idx = cond_blk;
        const cond_v = self.genExpr(node.child0);
        self.emit(.{ .op = .cond_jump, .src1 = cond_v, .target_block = body_blk, .alt_block = after_blk });

        if (self.loop_depth < self.loop_break.len) {
            self.loop_break[self.loop_depth] = after_blk;
            self.loop_continue[self.loop_depth] = cond_blk;
            self.loop_scope_depths[self.loop_depth] = self.scope_depth;
            self.loop_labels[self.loop_depth] = self.loopLabelOf(idx);
            self.loop_depth += 1;
        }

        self.cur_block_idx = body_blk;
        if (node.child1 != 0) self.genStmt(node.child1);
        if (!self.blockTerminated(self.cur_block_idx)) {
            self.emit(.{ .op = .jump, .target_block = cond_blk });
        }

        if (self.loop_depth > 0) self.loop_depth -= 1;
        self.cur_block_idx = after_blk;
    }

    // Compile-time integer value of an expression: a literal or a constant
    // identifier resolved by sema. Returns null when it is not constant.
    fn evalConstInt(self: *IRGen, node_idx: u32) ?i64 {
        const n = self.ast.nodes[node_idx];
        if (n.kind == .int_literal) return n.int_val;
        if (self.sema_info) |si| {
            if (si.is_const_val[node_idx]) return si.const_vals[node_idx];
        }
        return null;
    }

    fn genFor(self: *IRGen, idx: u32) void {
        const node = self.ast.nodes[idx];
        const loop_var_name = self.nodeText(idx);

        if (node.int_val == 1) {
            if ((node.flags & 2) != 0) {
                // inline for: unroll the body once per constant index. The
                // bounds must be compile-time constants; break/continue have
                // no loop to target and are rejected by the normal checks.
                const lo = self.evalConstInt(node.child0) orelse {
                    self.recordErrorAt(error.InvalidConstruct, node.source_id, node.line, node.col, "inline for bounds must be compile-time constants", .{});
                    return;
                };
                var hi = self.evalConstInt(node.child2) orelse {
                    self.recordErrorAt(error.InvalidConstruct, node.source_id, node.line, node.col, "inline for bounds must be compile-time constants", .{});
                    return;
                };
                if ((node.flags & 1) != 0) hi = hi + 1;
                self.pushScope();
                const var_slot = self.defineLocal(loop_var_name);
                var iv = lo;
                while (iv < hi) : (iv = iv + 1) {
                    const cv = self.allocVreg();
                    self.emit(.{ .op = .const_int, .dest = cv, .imm = iv });
                    self.emit(.{ .op = .store_local, .src1 = cv, .slot = var_slot });
                    if (node.child1 != 0) self.genBlockRoot(node.child1, false, false);
                }
                self.popScope();
                return;
            }

            // for i in start..end or start..=end
            const start_v = self.genExpr(node.child0);
            const end_v = self.genExpr(node.child2);
            const end_slot = self.allocHiddenSlot();
            self.emit(.{ .op = .store_local, .src1 = end_v, .slot = end_slot });

            self.pushScope();
            const var_slot = self.defineLocal(loop_var_name);
            self.emit(.{ .op = .store_local, .src1 = start_v, .slot = var_slot });

            const cond_blk = self.newBlock();
            const body_blk = self.newBlock();
            const step_blk = self.newBlock();
            const after_blk = self.newBlock();

            self.emit(.{ .op = .jump, .target_block = cond_blk });

            self.cur_block_idx = cond_blk;
            const cur_i = self.allocVreg();
            self.emit(.{ .op = .load_local, .dest = cur_i, .slot = var_slot });
            const end_loaded = self.allocVreg();
            self.emit(.{ .op = .load_local, .dest = end_loaded, .slot = end_slot });
            const cmp_v = self.allocVreg();
            const cmp_op: IROp = if ((node.flags & 1) != 0) .cmp_le else .cmp_lt;
            self.emit(.{ .op = cmp_op, .dest = cmp_v, .src1 = cur_i, .src2 = end_loaded });
            self.emit(.{ .op = .cond_jump, .src1 = cmp_v, .target_block = body_blk, .alt_block = after_blk });

            if (self.loop_depth < self.loop_break.len) {
                self.loop_break[self.loop_depth] = after_blk;
                self.loop_continue[self.loop_depth] = step_blk;
                self.loop_scope_depths[self.loop_depth] = self.scope_depth;
                self.loop_labels[self.loop_depth] = self.loopLabelOf(idx);
                self.loop_depth += 1;
            }

            self.cur_block_idx = body_blk;
            if (node.child1 != 0) self.genBlockRoot(node.child1, false, false);
            if (!self.blockTerminated(self.cur_block_idx)) {
                self.emit(.{ .op = .jump, .target_block = step_blk });
            }

            self.cur_block_idx = step_blk;
            const cur_i2 = self.allocVreg();
            self.emit(.{ .op = .load_local, .dest = cur_i2, .slot = var_slot });
            const one = self.allocVreg();
            self.emit(.{ .op = .const_int, .dest = one, .imm = 1 });
            const next_i = self.allocVreg();
            self.emit(.{ .op = .add, .dest = next_i, .src1 = cur_i2, .src2 = one });
            self.emit(.{ .op = .store_local, .src1 = next_i, .slot = var_slot });
            self.emit(.{ .op = .jump, .target_block = cond_blk });

            if (self.loop_depth > 0) self.loop_depth -= 1;
            self.popScope();
            self.cur_block_idx = after_blk;
        } else {
            // for elem in array (dynamic or fixed-size)
            const arr_v = self.genExpr(node.child0);
            const arr_slot = self.allocHiddenSlot();
            self.emit(.{ .op = .store_local, .src1 = arr_v, .slot = arr_slot });

            const idx_slot = self.allocHiddenSlot();
            const zero = self.allocVreg();
            self.emit(.{ .op = .const_int, .dest = zero, .imm = 0 });
            self.emit(.{ .op = .store_local, .src1 = zero, .slot = idx_slot });

            var fixed_len: ?u32 = null;
            var is_string_iter = false;
            var iter_stride: u64 = 8;
            var iter_nested = false;
            if (self.sema_info) |si| {
                if (si.node_types[node.child0] == .fixed_array) {
                    fixed_len = si.node_types[node.child0].fixed_array.len;
                    iter_stride = si.node_types[node.child0].fixedElemBytes();
                    iter_nested = si.node_types[node.child0].fixed_array.elem == .fixed_array;
                    if (iter_stride == 0) {
                        self.recordErrorAt(error.InvalidConstruct, node.source_id, node.line, node.col, "nested fixed array element size is unknown (inner length lost); bind the iterable to a typed local first", .{});
                        iter_stride = 8;
                    }
                }
                // Strings iterate byte by byte through the string ops, not
                // the dynamic-array ops (different handle layout): routing a
                // string through call_array_len/call_array_get faults.
                is_string_iter = si.node_types[node.child0] == .string;
            }

            const len_v = self.allocVreg();
            if (fixed_len) |flen| {
                self.emit(.{ .op = .const_int, .dest = len_v, .imm = @intCast(flen) });
            } else {
                var len_args: [8]u16 = @splat(0);
                len_args[0] = arr_v;
                self.emit(.{ .op = if (is_string_iter) .call_string_len else .call_array_len, .dest = len_v, .args = len_args, .arg_count = 1 });
            }
            const len_slot = self.allocHiddenSlot();
            self.emit(.{ .op = .store_local, .src1 = len_v, .slot = len_slot });

            self.pushScope();
            // Pair form `for i, v in xs`: the value variable takes the
            // extra_text name and the index variable (loop_var_name) gets
            // its own slot, refreshed from the hidden counter each round.
            const is_pair_form = (node.flags & 4) != 0;
            const value_var_name = if (is_pair_form)
                self.srcText(node.extra_text_start, node.extra_text_len, node.source_id)
            else
                loop_var_name;
            const var_slot = self.defineLocal(value_var_name);
            const index_var_slot: ?u16 = if (is_pair_form) self.defineLocal(loop_var_name) else null;

            const cond_blk = self.newBlock();
            const body_blk = self.newBlock();
            const step_blk = self.newBlock();
            const after_blk = self.newBlock();

            self.emit(.{ .op = .jump, .target_block = cond_blk });

            self.cur_block_idx = cond_blk;
            const cur_idx = self.allocVreg();
            self.emit(.{ .op = .load_local, .dest = cur_idx, .slot = idx_slot });
            const cur_len = self.allocVreg();
            self.emit(.{ .op = .load_local, .dest = cur_len, .slot = len_slot });
            const cmp_v = self.allocVreg();
            self.emit(.{ .op = .cmp_lt, .dest = cmp_v, .src1 = cur_idx, .src2 = cur_len });
            self.emit(.{ .op = .cond_jump, .src1 = cmp_v, .target_block = body_blk, .alt_block = after_blk });

            if (self.loop_depth < self.loop_break.len) {
                self.loop_break[self.loop_depth] = after_blk;
                self.loop_continue[self.loop_depth] = step_blk;
                self.loop_scope_depths[self.loop_depth] = self.scope_depth;
                self.loop_labels[self.loop_depth] = self.loopLabelOf(idx);
                self.loop_depth += 1;
            }

            self.cur_block_idx = body_blk;
            const arr_l = self.allocVreg();
            self.emit(.{ .op = .load_local, .dest = arr_l, .slot = arr_slot });
            const idx_l = self.allocVreg();
            self.emit(.{ .op = .load_local, .dest = idx_l, .slot = idx_slot });
            if (index_var_slot) |islot| {
                self.emit(.{ .op = .store_local, .src1 = idx_l, .slot = islot });
            }
            const elem_v = self.allocVreg();
            if (fixed_len != null and iter_nested) {
                // Nested rows: the loop variable binds the row ADDRESS
                // (inline in the outer aggregate), not a loaded scalar.
                const sv = self.constVregOf(@intCast(iter_stride));
                const off = self.allocVreg();
                self.emit(.{ .op = .mul, .dest = off, .src1 = idx_l, .src2 = sv });
                self.emit(.{ .op = .add, .dest = elem_v, .src1 = arr_l, .src2 = off });
            } else if (fixed_len != null) {
                const three = self.allocVreg();
                self.emit(.{ .op = .const_int, .dest = three, .imm = 3 });
                const off = self.allocVreg();
                self.emit(.{ .op = .shl, .dest = off, .src1 = idx_l, .src2 = three });
                const ep = self.allocVreg();
                self.emit(.{ .op = .add, .dest = ep, .src1 = arr_l, .src2 = off });
                self.emit(.{ .op = .deref_load, .dest = elem_v, .src1 = ep });
            } else {
                var get_args: [8]u16 = @splat(0);
                get_args[0] = arr_l;
                get_args[1] = idx_l;
                self.emit(.{ .op = if (is_string_iter) .call_string_char_at else .call_array_get, .dest = elem_v, .args = get_args, .arg_count = 2 });
            }
            self.emit(.{ .op = .store_local, .src1 = elem_v, .slot = var_slot });
            if (node.child1 != 0) self.genBlockRoot(node.child1, false, false);
            if (!self.blockTerminated(self.cur_block_idx)) {
                self.emit(.{ .op = .jump, .target_block = step_blk });
            }

            self.cur_block_idx = step_blk;
            const cur_idx2 = self.allocVreg();
            self.emit(.{ .op = .load_local, .dest = cur_idx2, .slot = idx_slot });
            const one = self.allocVreg();
            self.emit(.{ .op = .const_int, .dest = one, .imm = 1 });
            const next_idx = self.allocVreg();
            self.emit(.{ .op = .add, .dest = next_idx, .src1 = cur_idx2, .src2 = one });
            self.emit(.{ .op = .store_local, .src1 = next_idx, .slot = idx_slot });
            self.emit(.{ .op = .jump, .target_block = cond_blk });

            if (self.loop_depth > 0) self.loop_depth -= 1;
            self.popScope();
            self.cur_block_idx = after_blk;
        }
    }

    /// Lower `base[lo..hi]` (either bound may be omitted). Strings delegate
    /// to the `call_string_slice` runtime op. Arrays, fixed arrays, slices,
    /// and pointers copy the selected elements into a fresh dynamic array
    /// with a synthesized loop over existing IR ops, so every backend
    /// inherits the semantics. Bounds are half-open (0 <= lo <= hi <= len):
    /// fixed-length bases get a branchless `bounds_check` against len+1,
    /// the lo<=hi relation and raw pointers get a trapping branch, matching
    /// the language's trap-on-invalid-access rule (exit via unreachable_trap).
    fn genSlice(self: *IRGen, idx: u32) u16 {
        const node = self.ast.nodes[idx];
        const base_v = self.genExpr(node.child0);
        const base_ty = if (self.sema_info) |si| si.node_types[node.child0] else sema_mod.SemaType.unknown;
        if (base_ty == .fixed_array and base_ty.fixed_array.elem == .fixed_array) {
            self.recordErrorAt(error.InvalidConstruct, node.source_id, node.line, node.col, "slicing the outer dimension of a nested fixed array is not supported; slice a row instead, e.g. m[i][lo..hi]", .{});
            return 0;
        }
        const has_lo = (node.flags & 1) != 0;
        const has_hi = (node.flags & 2) != 0;

        if (base_ty == .string) {
            const lo_v = if (has_lo) self.genExpr(node.child1) else self.constVregOf(0);
            const hi_v = blk: {
                if (has_hi) break :blk self.genExpr(node.child2);
                var largs: [8]u16 = @splat(0);
                largs[0] = base_v;
                const lv = self.allocVreg();
                self.emit(.{ .op = .call_string_len, .dest = lv, .args = largs, .arg_count = 1 });
                break :blk lv;
            };
            var sargs: [8]u16 = @splat(0);
            sargs[0] = base_v;
            sargs[1] = lo_v;
            sargs[2] = hi_v;
            const dest = self.allocVreg();
            self.emit(.{ .op = .call_string_slice, .dest = dest, .args = sargs, .arg_count = 3 });
            return dest;
        }

        // Runtime length where one is knowable. Raw pointers have none:
        // sema requires both bounds for them, and the checks below degrade
        // to the lo<=hi trap (the same trust level as pointer indexing).
        const len_v: ?u16 = switch (base_ty) {
            .fixed_array => |fa| self.constVregOf(@intCast(fa.len)),
            .array => blk: {
                var largs: [8]u16 = @splat(0);
                largs[0] = base_v;
                const lv = self.allocVreg();
                self.emit(.{ .op = .call_array_len, .dest = lv, .args = largs, .arg_count = 1 });
                break :blk lv;
            },
            else => null,
        };
        const lo_v = if (has_lo) self.genExpr(node.child1) else self.constVregOf(0);
        const hi_v = if (has_hi) self.genExpr(node.child2) else (len_v orelse self.constVregOf(0));

        if (len_v) |lv| {
            const one = self.constVregOf(1);
            const lenp1 = self.allocVreg();
            self.emit(.{ .op = .add, .dest = lenp1, .src1 = lv, .src2 = one });
            self.emit(.{ .op = .bounds_check, .src1 = lo_v, .src2 = lenp1, .arg_count = 2 });
            self.emit(.{ .op = .bounds_check, .src1 = hi_v, .src2 = lenp1, .arg_count = 2 });
        }
        // lo <= hi (also rejects a negative hi when lo was omitted as 0).
        {
            const cmp_v = self.allocVreg();
            self.emit(.{ .op = .cmp_le, .dest = cmp_v, .src1 = lo_v, .src2 = hi_v });
            const ok_blk = self.newBlock();
            const trap_blk = self.newBlock();
            self.emit(.{ .op = .cond_jump, .src1 = cmp_v, .target_block = ok_blk, .alt_block = trap_blk });
            self.cur_block_idx = trap_blk;
            self.emit(.{ .op = .unreachable_trap });
            self.cur_block_idx = ok_blk;
        }

        const cap_v = self.allocVreg();
        self.emit(.{ .op = .sub, .dest = cap_v, .src1 = hi_v, .src2 = lo_v });
        const esize_v = self.constVregOf(8);
        var nargs: [8]u16 = @splat(0);
        nargs[0] = cap_v;
        nargs[1] = esize_v;
        const out_v = self.allocVreg();
        self.emit(.{ .op = .call_array_new, .dest = out_v, .args = nargs, .arg_count = 2 });

        const base_slot = self.allocHiddenSlot();
        self.emit(.{ .op = .store_local, .src1 = base_v, .slot = base_slot });
        const out_slot = self.allocHiddenSlot();
        self.emit(.{ .op = .store_local, .src1 = out_v, .slot = out_slot });
        const i_slot = self.allocHiddenSlot();
        self.emit(.{ .op = .store_local, .src1 = lo_v, .slot = i_slot });
        const hi_slot = self.allocHiddenSlot();
        self.emit(.{ .op = .store_local, .src1 = hi_v, .slot = hi_slot });

        const is_byte = base_ty == .ptr_byte or
            (base_ty == .fixed_array and (base_ty.fixed_array.elem == .u8 or base_ty.fixed_array.elem == .i8));
        const is_contiguous = base_ty == .fixed_array or base_ty == .ptr or base_ty == .ptr_struct or
            base_ty == .ptr_float or base_ty == .ptr_byte;

        const cond_blk = self.newBlock();
        const body_blk = self.newBlock();
        const step_blk = self.newBlock();
        const done_blk = self.newBlock();
        self.emit(.{ .op = .jump, .target_block = cond_blk });

        self.cur_block_idx = cond_blk;
        const cur_i = self.allocVreg();
        self.emit(.{ .op = .load_local, .dest = cur_i, .slot = i_slot });
        const cur_hi = self.allocVreg();
        self.emit(.{ .op = .load_local, .dest = cur_hi, .slot = hi_slot });
        const cmp_v = self.allocVreg();
        self.emit(.{ .op = .cmp_lt, .dest = cmp_v, .src1 = cur_i, .src2 = cur_hi });
        self.emit(.{ .op = .cond_jump, .src1 = cmp_v, .target_block = body_blk, .alt_block = done_blk });

        self.cur_block_idx = body_blk;
        const b_l = self.allocVreg();
        self.emit(.{ .op = .load_local, .dest = b_l, .slot = base_slot });
        const i_l = self.allocVreg();
        self.emit(.{ .op = .load_local, .dest = i_l, .slot = i_slot });
        const elem_v = self.allocVreg();
        if (is_contiguous) {
            if (is_byte) {
                // Byte element at base+i: form the address first.
                const ep = self.allocVreg();
                self.emit(.{ .op = .add, .dest = ep, .src1 = b_l, .src2 = i_l });
                var rargs: [8]u16 = @splat(0);
                rargs[0] = ep;
                self.emit(.{ .op = .call_read_byte, .dest = elem_v, .args = rargs, .arg_count = 1 });
            } else {
                const three = self.constVregOf(3);
                const off = self.allocVreg();
                self.emit(.{ .op = .shl, .dest = off, .src1 = i_l, .src2 = three });
                const ep = self.allocVreg();
                self.emit(.{ .op = .add, .dest = ep, .src1 = b_l, .src2 = off });
                self.emit(.{ .op = .deref_load, .dest = elem_v, .src1 = ep });
            }
        } else {
            var gargs: [8]u16 = @splat(0);
            gargs[0] = b_l;
            gargs[1] = i_l;
            self.emit(.{ .op = .call_array_get, .dest = elem_v, .args = gargs, .arg_count = 2 });
        }
        const o_l = self.allocVreg();
        self.emit(.{ .op = .load_local, .dest = o_l, .slot = out_slot });
        var pargs: [8]u16 = @splat(0);
        pargs[0] = o_l;
        pargs[1] = elem_v;
        self.emit(.{ .op = .call_array_push, .dest = 0, .args = pargs, .arg_count = 2 });
        self.emit(.{ .op = .jump, .target_block = step_blk });

        self.cur_block_idx = step_blk;
        const ci2 = self.allocVreg();
        self.emit(.{ .op = .load_local, .dest = ci2, .slot = i_slot });
        const one_v = self.constVregOf(1);
        const ni = self.allocVreg();
        self.emit(.{ .op = .add, .dest = ni, .src1 = ci2, .src2 = one_v });
        self.emit(.{ .op = .store_local, .src1 = ni, .slot = i_slot });
        self.emit(.{ .op = .jump, .target_block = cond_blk });

        self.cur_block_idx = done_blk;
        const res_v = self.allocVreg();
        self.emit(.{ .op = .load_local, .dest = res_v, .slot = out_slot });
        return res_v;
    }

    fn resolveFieldOffset(self: *const IRGen, field_access_idx: u32) u32 {
        if (self.sema_info) |si| {
            return si.field_offsets[field_access_idx];
        }
        const fname = self.nodeText(field_access_idx);
        const sc = @min(@as(u32, self.ast.struct_count), @as(u32, @intCast(self.ast.struct_defs.len)));
        for (0..sc) |i| {
            const sd = self.ast.struct_defs[i];
            const fc = @min(sd.field_count, @as(u32, 32));
            for (0..fc) |fi| {
                const df = sd.fields[fi];
                const dfname = self.srcText(df.name_start, df.name_len, sd.source_id);
                if (eql(dfname, fname)) return df.offset;
            }
        }
        return 0;
    }

    fn unescapeString(raw: []const u8, out: *[4096]u8) []const u8 {
        var len: usize = 0;
        var i: usize = 0;
        while (i < raw.len and len < out.len) : (i += 1) {
            if (raw[i] == '\\' and i + 1 < raw.len) {
                i += 1;
                switch (raw[i]) {
                    'n' => out[len] = '\n',
                    'r' => out[len] = '\r',
                    't' => out[len] = '\t',
                    '\\' => out[len] = '\\',
                    '"' => out[len] = '"',
                    '\'' => out[len] = '\'',
                    '0' => out[len] = 0,
                    'x' => {
                        if (i + 2 < raw.len) {
                            out[len] = std.fmt.parseInt(u8, raw[i + 1 .. i + 3], 16) catch 'x';
                            i += 2;
                        } else {
                            out[len] = 'x';
                        }
                    },
                    else => out[len] = raw[i],
                }
            } else {
                out[len] = raw[i];
            }
            len += 1;
        }
        return out[0..len];
    }

    fn isStringBinOp(self: *const IRGen, expr_idx: u32, node: ASTNode) bool {
        if (self.sema_info) |si| return si.is_string_op[expr_idx];
        return self.looksLikeStringExpr(node.child0) or self.looksLikeStringExpr(node.child1);
    }

    fn looksLikeStringExpr(self: *const IRGen, idx: u32) bool {
        if (idx == 0) return false;
        const n = self.ast.nodes[idx];
        if (n.kind == .string_literal) return true;
        if (n.kind == .call_expr and n.child0 != 0) {
            const cname = self.nodeText(n.child0);
            return eql(cname, "@string_new") or eql(cname, "@string_concat") or
                eql(cname, "@string_sub") or eql(cname, "@string_slice") or eql(cname, "@int_to_string");
        }
        if (n.kind == .binary_expr) {
            const op: TokenKind = @fromBackingInt(@intCast(n.op));
            if (op == .plus) return self.looksLikeStringExpr(n.child0) or self.looksLikeStringExpr(n.child1);
        }
        return false;
    }

    fn genMatchBody(self: *IRGen, body_idx: u32) u16 {
        if (body_idx == 0) {
            const z = self.allocVreg();
            self.emit(.{ .op = .const_int, .dest = z, .imm = 0 });
            return z;
        }
        const bn = self.ast.nodes[body_idx];
        if (bn.kind == .block) {
            self.pushScope();
            var st = bn.child0;
            var last_v: u16 = 0;
            while (st != 0) {
                if (self.blockTerminated(self.cur_block_idx)) break;
                const next = self.ast.stmt_chains[st];
                if (next == 0 and self.isTailReturnExpr(st)) {
                    last_v = self.genExpr(st);
                } else {
                    self.genStmt(st);
                }
                st = next;
            }
            self.popScope();
            if (last_v == 0 and !self.blockTerminated(self.cur_block_idx)) {
                last_v = self.allocVreg();
                self.emit(.{ .op = .const_int, .dest = last_v, .imm = 0 });
            }
            return last_v;
        }
        if (bn.kind == .expr_stmt and bn.child0 != 0) {
            if (sema_mod.Sema.isExprKind(self.ast.nodes[bn.child0].kind)) return self.genExpr(bn.child0);
        }
        if (sema_mod.Sema.isExprKind(bn.kind)) return self.genExpr(body_idx);
        self.genStmt(body_idx);
        if (!self.blockTerminated(self.cur_block_idx)) {
            const z = self.allocVreg();
            self.emit(.{ .op = .const_int, .dest = z, .imm = 0 });
            return z;
        }
        return 0;
    }

    /// Generate an expression, converting compile-time integer constants
    /// that sema adopted for float slots (`let f: f64 = 1`, `f + 1` with a
    /// literal operand, `[1.5, 2]` elements). Sema flags such nodes with
    /// is_float_op while their node type remains int; convert the integer
    /// result to f64 bits here, at the one choke point every expression
    /// generation flows through. Genuine float nodes (type .float) are
    /// untouched.
    fn genExpr(self: *IRGen, idx: u32) u16 {
        const v = self.genExprInner(idx);
        if (v == 0) return v;
        if (self.sema_info) |si| {
            if (idx < si.is_float_op.len and idx < si.node_types.len and si.is_float_op[idx] and si.node_types[idx].isInt() and self.ast.nodes[idx].kind != .cast_expr) {
                const dv = self.allocVreg();
                self.emit(.{ .op = if (si.node_types[idx].isUnsigned()) .uitof else .itof, .dest = dv, .src1 = v });
                return dv;
            }
        }
        return v;
    }

    fn genExprInner(self: *IRGen, idx: u32) u16 {
        const res_v = self.genExprRaw(idx);
        if (idx != 0 and self.ast.nodes[idx].kind != .cast_expr) {
            return self.wrapDynTraitIfNeeded(idx, res_v);
        }
        return res_v;
    }

    fn wrapDynTraitIfNeeded(self: *IRGen, expr_idx: u32, val_v: u16) u16 {
        const si = self.sema_info orelse return val_v;
        const imp1 = si.trait_impl_idx[expr_idx];
        if (imp1 == 0) return val_v;
        if (self.ast.nodes[expr_idx].kind == .method_call) return val_v;
        const imp_i = imp1 - 1;
        if (imp_i >= self.ast.trait_impl_count) return val_v;
        const imp = self.ast.trait_impls[imp_i];
        if (imp.trait_idx >= self.ast.trait_count) return val_v;
        const td = self.ast.trait_defs[imp.trait_idx];
        const mc = @max(td.method_count, 1);
        const sz_v = self.allocVreg();
        self.emit(.{ .op = .const_int, .dest = sz_v, .imm = @intCast((1 + mc) * 8) });
        var margs: [8]u16 = @splat(0);
        margs[0] = sz_v;
        const fat_v = self.allocVreg();
        self.emit(.{ .op = .call_malloc, .dest = fat_v, .args = margs, .arg_count = 1 });
        self.emit(.{ .op = .field_store, .src1 = fat_v, .src2 = val_v, .field_offset = 0 });
        for (0..td.method_count) |mi| {
            const tm = td.methods[mi];
            const mname = self.srcText(tm.name.start, tm.name.len, tm.name.source_id);
            const mfi = self.findFn(mname, imp.struct_idx + 1) orelse continue;
            const mfn = &self.mod.fns[mfi];
            const fptr_v = self.allocVreg();
            self.emit(.{
                .op = .fn_addr,
                .dest = fptr_v,
                .fn_name_start = mfn.name_start,
                .fn_name_len = @intCast(mfn.name_len),
                .fn_source_id = mfn.source_id,
                .callee_fn_idx = @intCast(mfi),
            });
            self.emit(.{ .op = .field_store, .src1 = fat_v, .src2 = fptr_v, .field_offset = @intCast((1 + mi) * 8) });
        }
        return fat_v;
    }

    fn allocEnumVariant(self: *IRGen, ei: u32, vi: u32, arg_vregs: []const u16) u16 {
        const ed = self.ast.enum_defs[ei];
        const ev = ed.variants[vi];
        var max_p: u32 = 1;
        const vc = @min(ed.variant_count, @as(u32, @intCast(ed.variants.len)));
        for (0..vc) |k| max_p = @max(max_p, ed.variants[k].payload_count);
        const sz_v = self.allocVreg();
        self.emit(.{ .op = .const_int, .dest = sz_v, .imm = @intCast((1 + max_p) * 8) });
        var margs: [8]u16 = @splat(0);
        margs[0] = sz_v;
        const ptr_v = self.allocVreg();
        self.emit(.{ .op = .call_malloc, .dest = ptr_v, .args = margs, .arg_count = 1 });
        const tag_v = self.allocVreg();
        self.emit(.{ .op = .const_int, .dest = tag_v, .imm = ev.value });
        self.emit(.{ .op = .field_store, .src1 = ptr_v, .src2 = tag_v, .field_offset = 0 });
        for (arg_vregs, 0..) |av, pk| {
            self.emit(.{ .op = .field_store, .src1 = ptr_v, .src2 = av, .field_offset = @intCast((1 + pk) * 8) });
        }
        return ptr_v;
    }

    fn emitMatchPatternCheck(self: *IRGen, pat: u32, scrut_v: u16, scrut_tag: u16, is_tagged_enum: bool, scrut_ty: sema_mod.SemaType) u16 {
        const pn = self.ast.nodes[pat];
        if (pn.kind == .tuple_lit) {
            var elem = pn.child0;
            var offset: u16 = 0;
            var result = self.intConst(1);
            while (elem != 0) : (elem = self.ast.nodes[elem].child1) {
                const child = self.ast.nodes[elem].child0;
                const value = self.allocVreg();
                self.emit(.{ .op = .field_access, .dest = value, .src1 = scrut_v, .field_offset = offset });
                const ty = if (self.sema_info) |si| si.node_types[child] else sema_mod.SemaType.unknown;
                const tagged = ty == .enum_t and self.ast.enum_defs[ty.enum_t].has_payloads;
                var tag = value;
                if (tagged) {
                    tag = self.allocVreg();
                    self.emit(.{ .op = .field_access, .dest = tag, .src1 = value, .field_offset = 0 });
                }
                const matched = self.emitMatchPatternCheck(child, value, tag, tagged, ty);
                result = self.intBinary(.bit_and, result, matched);
                offset += 8;
            }
            return result;
        }
        if (pn.kind == .binary_expr) {
            const op: TokenKind = @fromBackingInt(@intCast(pn.op));
            if (op == .dot_dot or op == .dot_dot_eq) {
                const lo_v = self.genExpr(pn.child0);
                const hi_v = self.genExpr(pn.child1);
                const ge_v = self.allocVreg();
                self.emit(.{ .op = if (scrut_ty.isUnsigned()) .ucmp_ge else .cmp_ge, .dest = ge_v, .src1 = scrut_v, .src2 = lo_v });
                const hi_cmp: IROp = if (scrut_ty.isUnsigned())
                    (if (op == .dot_dot_eq) .ucmp_le else .ucmp_lt)
                else
                    (if (op == .dot_dot_eq) .cmp_le else .cmp_lt);
                const lt_v = self.allocVreg();
                self.emit(.{ .op = hi_cmp, .dest = lt_v, .src1 = scrut_v, .src2 = hi_v });
                const both = self.allocVreg();
                self.emit(.{ .op = .bit_and, .dest = both, .src1 = ge_v, .src2 = lt_v });
                return both;
            }
        }
        if (self.sema_info) |si| {
            if (si.enum_def_idx[pat] > 0) {
                const tv = self.allocVreg();
                self.emit(.{ .op = .const_int, .dest = tv, .imm = si.const_vals[pat] });
                const eq_v = self.allocVreg();
                const lhs = if (is_tagged_enum) scrut_tag else scrut_v;
                self.emit(.{ .op = .cmp_eq, .dest = eq_v, .src1 = lhs, .src2 = tv });
                // Keep every payload load dominated by the matching tag.
                // An unmatched variant may have fewer fields or other types.
                if (pn.child2 == 0 or (pn.kind != .call_expr and pn.kind != .scoped_access)) return eq_v;
                const result_slot = self.allocHiddenSlot();
                const zero = self.intConst(0);
                self.emit(.{ .op = .store_local, .src1 = zero, .slot = result_slot });
                const payload_block = self.newBlock();
                const done_block = self.newBlock();
                self.emit(.{ .op = .cond_jump, .src1 = eq_v, .target_block = payload_block, .alt_block = done_block });
                self.cur_block_idx = payload_block;
                var result = self.intConst(1);
                var ai = pn.child2;
                var offset: u16 = 8;
                while (ai != 0) : (ai = self.ast.nodes[ai].child1) {
                    const child = self.ast.nodes[ai].child0;
                    const value = self.allocVreg();
                    self.emit(.{ .op = .field_access, .dest = value, .src1 = scrut_v, .field_offset = offset });
                    const ty = si.node_types[child];
                    const tagged = ty == .enum_t and self.ast.enum_defs[ty.enum_t].has_payloads;
                    var tag = value;
                    if (tagged) {
                        tag = self.allocVreg();
                        self.emit(.{ .op = .field_access, .dest = tag, .src1 = value, .field_offset = 0 });
                    }
                    const matched = self.emitMatchPatternCheck(child, value, tag, tagged, ty);
                    result = self.intBinary(.bit_and, result, matched);
                    offset += 8;
                }
                self.emit(.{ .op = .store_local, .src1 = result, .slot = result_slot });
                self.emit(.{ .op = .jump, .target_block = done_block });
                self.cur_block_idx = done_block;
                const matched = self.allocVreg();
                self.emit(.{ .op = .load_local, .dest = matched, .slot = result_slot });
                return matched;
            }
        }
        if (pn.kind == .identifier) {
            const pname = self.nodeText(pat);
            if (eql(pname, "_")) {
                const one = self.allocVreg();
                self.emit(.{ .op = .const_int, .dest = one, .imm = 1 });
                return one;
            }
            if (if (self.sema_info) |si| si.is_pattern_binding[pat] else false) {
                const one = self.allocVreg();
                self.emit(.{ .op = .const_int, .dest = one, .imm = 1 });
                return one;
            }
        }
        const pat_v = self.genExpr(pat);
        if (scrut_ty == .string or pn.kind == .string_literal) {
            var sargs: [8]u16 = @splat(0);
            sargs[0] = scrut_v;
            sargs[1] = pat_v;
            const eq_v = self.allocVreg();
            self.emit(.{ .op = .call_string_eq, .dest = eq_v, .args = sargs, .arg_count = 2 });
            return eq_v;
        }
        if (scrut_ty == .float or pn.kind == .float_literal) {
            const eq_v = self.allocVreg();
            self.emit(.{ .op = .fcmp_eq, .dest = eq_v, .src1 = scrut_v, .src2 = pat_v });
            return eq_v;
        }
        const eq_v = self.allocVreg();
        self.emit(.{ .op = .cmp_eq, .dest = eq_v, .src1 = scrut_v, .src2 = pat_v });
        return eq_v;
    }

    fn bindMatchPatVars(self: *IRGen, pat: u32, scrut_v: u16) void {
        const pn = self.ast.nodes[pat];
        if (pn.kind == .tuple_lit) {
            var elem = pn.child0;
            var offset: u16 = 0;
            while (elem != 0) : (elem = self.ast.nodes[elem].child1) {
                const value = self.allocVreg();
                self.emit(.{ .op = .field_access, .dest = value, .src1 = scrut_v, .field_offset = offset });
                self.bindMatchPatVars(self.ast.nodes[elem].child0, value);
                offset += 8;
            }
            return;
        }
        if (self.sema_info) |si| {
            if (si.enum_def_idx[pat] > 0) {
                var args_head: u32 = 0;
                if (pn.kind == .call_expr or (pn.kind == .scoped_access and pn.flags == 1)) {
                    args_head = pn.child2;
                }
                var ai = args_head;
                var pk: u16 = 0;
                while (ai != 0) : ({
                    ai = self.ast.nodes[ai].child1;
                    pk += 1;
                }) {
                    const arg = self.ast.nodes[ai].child0;
                    if (arg != 0 and arg < self.ast.count) {
                        const pv = self.allocVreg();
                        self.emit(.{ .op = .field_access, .dest = pv, .src1 = scrut_v, .field_offset = (1 + pk) * 8 });
                        self.bindMatchPatVars(arg, pv);
                    }
                }
                return;
            }
        }
        if (pn.kind == .identifier) {
            const pname = self.nodeText(pat);
            if (!eql(pname, "_") and (if (self.sema_info) |si| si.is_pattern_binding[pat] else false)) {
                const pslot = self.defineLocal(pname);
                self.emit(.{ .op = .store_local, .src1 = scrut_v, .slot = pslot });
            }
        }
    }

    fn genExprRaw(self: *IRGen, idx: u32) u16 {
        if (idx == 0 or self.first_error != null) return 0;
        const node = self.ast.nodes[idx];

        // Check Sema-resolved constant value (const ident, non-payload Enum.Variant, fixed_array.len)
        if (self.sema_info) |si| {
            if (si.is_const_val[idx]) {
                const cv = self.allocVreg();
                self.emit(.{ .op = .const_int, .dest = cv, .imm = si.const_vals[idx] });
                return cv;
            }
        }

        switch (node.kind) {
            .int_literal, .float_literal => {
                const v = self.allocVreg();
                self.emit(.{ .op = .const_int, .dest = v, .imm = node.int_val });
                return v;
            },
            .string_literal => {
                const raw = self.srcText(node.text_start, node.text_len, node.source_id);
                var decoded_buf: [4096]u8 = undefined;
                const decoded = unescapeString(raw, &decoded_buf);
                const str_idx = self.mod.addString(decoded);
                const v = self.allocVreg();
                self.emit(.{ .op = .const_str, .dest = v, .str_idx = @intCast(str_idx), .str_len = @intCast(decoded.len) });
                return v;
            },
            .identifier => {
                const name = self.nodeText(idx);
                if (self.findSlot(name)) |slot| {
                    const v = self.allocVreg();
                    self.emit(.{ .op = .load_local, .dest = v, .slot = slot });
                    return v;
                }
                if (self.findFn(name, 0)) |target_fi| {
                    if (self.getOrCreateFnWrapper(target_fi)) |wfi| {
                        const sz_v = self.allocVreg();
                        self.emit(.{ .op = .const_int, .dest = sz_v, .imm = 8 });
                        var margs: [8]u16 = @splat(0);
                        margs[0] = sz_v;
                        const cl_v = self.allocVreg();
                        self.emit(.{ .op = .call_malloc, .dest = cl_v, .args = margs, .arg_count = 1 });
                        const wfn = &self.mod.fns[wfi];
                        const fptr_v = self.allocVreg();
                        self.emit(.{
                            .op = .fn_addr,
                            .dest = fptr_v,
                            .fn_name_start = wfn.name_start,
                            .fn_name_len = @intCast(wfn.name_len),
                            .fn_source_id = wfn.source_id,
                            .callee_fn_idx = @intCast(wfi),
                        });
                        self.emit(.{ .op = .field_store, .src1 = cl_v, .src2 = fptr_v, .field_offset = 0 });
                        return cl_v;
                    }
                }
                self.recordErrorAt(error.UndefinedVariable, node.source_id, node.line, node.col, "undefined variable '{s}'", .{name});
                return 0;
            },
            .unary_expr => {
                const op: TokenKind = @fromBackingInt(@intCast(node.op));
                const operand_v = self.genExpr(node.child0);
                const is_flt = if (self.sema_info) |si| si.is_float_op[idx] else false;
                const v = self.allocVreg();
                const ir_op: IROp = switch (op) {
                    .plus => .copy,
                    .minus => if (is_flt) .fneg else .neg,
                    .bang => .logic_not,
                    .tilde => .bit_not,
                    else => .neg,
                };
                self.emit(.{ .op = ir_op, .dest = v, .src1 = operand_v });
                return v;
            },
            .cast_expr => {
                const src_v = self.genExpr(node.child0);
                if (self.sema_info) |si| {
                    if (si.trait_impl_idx[idx] > 0) {
                        return self.wrapDynTraitIfNeeded(idx, src_v);
                    }
                    const src_ty = si.node_types[node.child0];
                    const dst_ty = si.node_types[idx];
                    if (src_ty.isInt() and dst_ty == .float) {
                        const dv = self.allocVreg();
                        self.emit(.{ .op = if (src_ty.isUnsigned()) .uitof else .itof, .dest = dv, .src1 = src_v });
                        if (dst_ty.float == 32) {
                            const rounded = self.allocVreg();
                            self.emit(.{ .op = .f64_to_f32, .dest = rounded, .src1 = dv });
                            return rounded;
                        }
                        return dv;
                    }
                    if (src_ty == .float and dst_ty.isInt()) {
                        const converted = self.allocVreg();
                        self.emit(.{ .op = if (dst_ty.isUnsigned()) .ftou else .ftoi, .dest = converted, .src1 = src_v });
                        const narrow_op: ?IROp = switch (node.type_tag) {
                            .i8 => .sext8,
                            .i16 => .sext16,
                            .i32 => .sext32,
                            .u8 => .zext8,
                            .u16 => .zext16,
                            .u32 => .zext32,
                            else => null,
                        };
                        if (narrow_op) |op| {
                            const narrowed = self.allocVreg();
                            self.emit(.{ .op = op, .dest = narrowed, .src1 = converted });
                            return narrowed;
                        }
                        return converted;
                    }
                    if (src_ty == .float and dst_ty == .float and src_ty.float != dst_ty.float) {
                        // Narrow storage formats round the f64 value
                        // (bf16 = 7 fraction bits over f32's range, f16 = 10
                        // over f16's range, fp8 = 3 over e4m3's range).
                        // Widening from them is exact: the value is an f64.
                        if (dst_ty.float == 8) return self.genFloatFormatRound(src_v, 7, 897, 0x47F0000000000000, 0x7FF0000000000000);
                        if (dst_ty.float == 16) return self.genFloatFormatRound(src_v, 10, 1009, 0x40F0000000000000, 0x7FF0000000000000);
                        if (dst_ty.float == 4) return self.genFloatFormatRound(src_v, 3, 1017, 0x407C000000000000, 0x407C000000000000);
                        if (src_ty.float == 8 or src_ty.float == 16 or src_ty.float == 4) {
                            if (dst_ty.float == 32) {
                                const rv = self.allocVreg();
                                self.emit(.{ .op = .f64_to_f32, .dest = rv, .src1 = src_v });
                                return rv;
                            }
                            return src_v;
                        }
                        const dv = self.allocVreg();
                        const cop: IROp = if (dst_ty.float == 32) .f64_to_f32 else .f32_to_f64;
                        self.emit(.{ .op = cop, .dest = dv, .src1 = src_v });
                        return dv;
                    }
                }
                const cast_op: ?IROp = switch (node.type_tag) {
                    .i8 => .sext8,
                    .i16 => .sext16,
                    .i32 => .sext32,
                    .u8 => .zext8,
                    .u16 => .zext16,
                    .u32 => .zext32,
                    else => null,
                };
                if (cast_op) |cop| {
                    const dv = self.allocVreg();
                    self.emit(.{ .op = cop, .dest = dv, .src1 = src_v });
                    return dv;
                }
                return src_v;
            },
            .binary_expr => {
                const op: TokenKind = @fromBackingInt(@intCast(node.op));
                if (op == .and_and) return self.genLogicalAnd(node.child0, node.child1);
                if (op == .pipe_pipe) return self.genLogicalOr(node.child0, node.child1);

                const lhs_v = self.genExpr(node.child0);
                const rhs_v = self.genExpr(node.child1);
                if (op == .star_star) return self.genPower(lhs_v, rhs_v);

                if (self.isStringBinOp(idx, node)) {
                    var sargs: [8]u16 = @splat(0);
                    sargs[0] = lhs_v;
                    sargs[1] = rhs_v;
                    if (op == .plus) {
                        const dest = self.allocVreg();
                        self.emit(.{ .op = .call_string_concat, .dest = dest, .args = sargs, .arg_count = 2 });
                        return dest;
                    } else if (op == .eq) {
                        const dest = self.allocVreg();
                        self.emit(.{ .op = .call_string_eq, .dest = dest, .args = sargs, .arg_count = 2 });
                        return dest;
                    } else if (op == .ne) {
                        const eq_v = self.allocVreg();
                        self.emit(.{ .op = .call_string_eq, .dest = eq_v, .args = sargs, .arg_count = 2 });
                        const dest = self.allocVreg();
                        self.emit(.{ .op = .logic_not, .dest = dest, .src1 = eq_v });
                        return dest;
                    }
                }

                // Elementwise fixed-array arithmetic (sema proved matching
                // lengths and element types): unroll one scalar op per lane.
                if (self.sema_info) |si| {
                    if (si.is_vec_op[idx]) return self.genVecBinOp(node, op);
                }

                const is_flt = if (self.sema_info) |si| si.is_float_op[idx] else false;
                if (is_flt) {
                    const fv = self.allocVreg();
                    const fop: IROp = switch (op) {
                        .plus => .fadd,
                        .minus => .fsub,
                        .star => .fmul,
                        .slash => .fdiv,
                        .eq => .fcmp_eq,
                        .ne => .fcmp_ne,
                        .lt => .fcmp_lt,
                        .le => .fcmp_le,
                        .gt => .fcmp_gt,
                        .ge => .fcmp_ge,
                        else => .fadd,
                    };
                    self.emit(.{ .op = fop, .dest = fv, .src1 = lhs_v, .src2 = rhs_v });
                    return fv;
                }

                const is_uns = if (self.sema_info) |si| si.is_unsigned_op[idx] else false;
                const v = self.allocVreg();
                const ir_op: IROp = switch (op) {
                    .plus => .add,
                    .minus => .sub,
                    .star => .mul,
                    .slash => if (is_uns) .udiv else .div,
                    .percent => if (is_uns) .umod else .mod,
                    .lshift => .shl,
                    .rshift => if (is_uns) .ushr else .shr,
                    .amp => .bit_and,
                    .pipe => .bit_or,
                    .caret => .bit_xor,
                    .eq => .cmp_eq,
                    .ne => .cmp_ne,
                    .lt => if (is_uns) .ucmp_lt else .cmp_lt,
                    .le => if (is_uns) .ucmp_le else .cmp_le,
                    .gt => if (is_uns) .ucmp_gt else .cmp_gt,
                    .ge => if (is_uns) .ucmp_ge else .cmp_ge,
                    else => .add,
                };
                self.emit(.{ .op = ir_op, .dest = v, .src1 = lhs_v, .src2 = rhs_v });
                return v;
            },
            .if_stmt => return self.genIfExpr(idx),
            .ternary_expr => {
                const res_slot = self.allocHiddenSlot();
                const cond_v = self.genExpr(node.child0);
                const then_blk = self.newBlock();
                const else_blk = self.newBlock();
                const merge_blk = self.newBlock();

                self.emit(.{ .op = .cond_jump, .src1 = cond_v, .target_block = then_blk, .alt_block = else_blk });

                self.cur_block_idx = then_blk;
                const tv = self.genExpr(node.child1);
                if (!self.blockTerminated(self.cur_block_idx)) {
                    self.emit(.{ .op = .store_local, .src1 = tv, .slot = res_slot });
                    self.emit(.{ .op = .jump, .target_block = merge_blk });
                }

                self.cur_block_idx = else_blk;
                const ev = self.genExpr(node.child2);
                if (!self.blockTerminated(self.cur_block_idx)) {
                    self.emit(.{ .op = .store_local, .src1 = ev, .slot = res_slot });
                    self.emit(.{ .op = .jump, .target_block = merge_blk });
                }

                self.cur_block_idx = merge_blk;
                const res_v = self.allocVreg();
                self.emit(.{ .op = .load_local, .dest = res_v, .slot = res_slot });
                return res_v;
            },
            .match_expr => {
                const res_slot = self.allocHiddenSlot();
                const zero_v = self.allocVreg();
                self.emit(.{ .op = .const_int, .dest = zero_v, .imm = 0 });
                self.emit(.{ .op = .store_local, .src1 = zero_v, .slot = res_slot });

                const scrut_v = self.genExpr(node.child0);
                const scrut_ty = if (self.sema_info) |si| si.node_types[node.child0] else sema_mod.SemaType.i64_t;
                const is_tagged_enum = (scrut_ty == .enum_t and self.ast.enum_defs[scrut_ty.enum_t].has_payloads);
                var scrut_tag: u16 = scrut_v;
                if (is_tagged_enum) {
                    scrut_tag = self.allocVreg();
                    self.emit(.{ .op = .field_access, .dest = scrut_tag, .src1 = scrut_v, .field_offset = 0 });
                }
                const merge_blk = self.newBlock();

                var arm = node.child1;
                while (arm != 0) : (arm = self.ast.nodes[arm].child2) {
                    const arm_node = self.ast.nodes[arm];
                    const body_blk = self.newBlock();
                    const next_arm_blk = self.newBlock();

                    var pat = arm_node.child0;
                    const first_pat = pat;
                    while (pat != 0) {
                        const next_pat = self.ast.stmt_chains[pat];
                        const eq_v = self.emitMatchPatternCheck(pat, scrut_v, scrut_tag, is_tagged_enum, scrut_ty);
                        if (next_pat != 0) {
                            const try_next_pat = self.newBlock();
                            self.emit(.{ .op = .cond_jump, .src1 = eq_v, .target_block = body_blk, .alt_block = try_next_pat });
                            self.cur_block_idx = try_next_pat;
                        } else {
                            self.emit(.{ .op = .cond_jump, .src1 = eq_v, .target_block = body_blk, .alt_block = next_arm_blk });
                        }
                        pat = next_pat;
                    }

                    self.cur_block_idx = body_blk;
                    self.pushScope();
                    if (first_pat != 0 and self.ast.stmt_chains[first_pat] == 0) {
                        self.bindMatchPatVars(first_pat, scrut_v);
                    }
                    if (arm_node.extra != 0) {
                        const g_v = self.genExpr(arm_node.extra);
                        const run_blk = self.newBlock();
                        const fail_guard_blk = self.newBlock();
                        self.emit(.{ .op = .cond_jump, .src1 = g_v, .target_block = run_blk, .alt_block = fail_guard_blk });
                        self.cur_block_idx = fail_guard_blk;
                        self.popScope();
                        self.emit(.{ .op = .jump, .target_block = next_arm_blk });
                        self.cur_block_idx = run_blk;
                        self.pushScope();
                        if (first_pat != 0 and self.ast.stmt_chains[first_pat] == 0) {
                            self.bindMatchPatVars(first_pat, scrut_v);
                        }
                    }
                    const bv = self.genMatchBody(arm_node.child1);
                    self.popScope();
                    if (!self.blockTerminated(self.cur_block_idx)) {
                        self.emit(.{ .op = .store_local, .src1 = bv, .slot = res_slot });
                        self.emit(.{ .op = .jump, .target_block = merge_blk });
                    }

                    self.cur_block_idx = next_arm_blk;
                }

                if (node.child2 != 0) {
                    const dv = self.genMatchBody(node.child2);
                    if (!self.blockTerminated(self.cur_block_idx)) {
                        self.emit(.{ .op = .store_local, .src1 = dv, .slot = res_slot });
                        self.emit(.{ .op = .jump, .target_block = merge_blk });
                    }
                } else {
                    self.emit(.{ .op = .unreachable_trap });
                }

                self.cur_block_idx = merge_blk;
                const out_v = self.allocVreg();
                self.emit(.{ .op = .load_local, .dest = out_v, .slot = res_slot });
                return out_v;
            },
            .tuple_lit => {
                const cnt: u32 = @max(@as(u32, @intCast(node.int_val)), 1);
                const sz_v = self.allocVreg();
                self.emit(.{ .op = .const_int, .dest = sz_v, .imm = @intCast(cnt * 8) });
                var margs: [8]u16 = @splat(0);
                margs[0] = sz_v;
                const tup_v = self.allocVreg();
                self.emit(.{ .op = .call_malloc, .dest = tup_v, .args = margs, .arg_count = 1 });
                var elem = node.child0;
                var off: u16 = 0;
                while (elem != 0) : ({
                    elem = self.ast.nodes[elem].child1;
                    off += 8;
                }) {
                    const ev = self.genExpr(self.ast.nodes[elem].child0);
                    self.emit(.{ .op = .field_store, .src1 = tup_v, .src2 = ev, .field_offset = off });
                }
                return tup_v;
            },
            .closure_expr => {
                const closure_fi = self.findFnByAstIdx(idx) orelse {
                    self.recordErrorAt(error.UndefinedFunctionCall, node.source_id, node.line, node.col, "unregistered closure", .{});
                    return 0;
                };
                var cap_count: u32 = 0;
                if (self.sema_info) |si| {
                    const cid1 = si.closure_ids[idx];
                    if (cid1 > 0 and cid1 - 1 < si.closure_count) {
                        cap_count = si.closures[cid1 - 1].capture_count;
                    }
                }
                const sz_v = self.allocVreg();
                self.emit(.{ .op = .const_int, .dest = sz_v, .imm = @intCast((1 + cap_count) * 8) });
                var margs: [8]u16 = @splat(0);
                margs[0] = sz_v;
                const cl_v = self.allocVreg();
                self.emit(.{ .op = .call_malloc, .dest = cl_v, .args = margs, .arg_count = 1 });
                const cfn = &self.mod.fns[closure_fi];
                const fptr_v = self.allocVreg();
                self.emit(.{
                    .op = .fn_addr,
                    .dest = fptr_v,
                    .fn_name_start = cfn.name_start,
                    .fn_name_len = @intCast(cfn.name_len),
                    .fn_source_id = cfn.source_id,
                    .callee_fn_idx = @intCast(closure_fi),
                });
                self.emit(.{ .op = .field_store, .src1 = cl_v, .src2 = fptr_v, .field_offset = 0 });
                if (cap_count > 0) {
                    const si = self.sema_info.?;
                    const ci = si.closures[si.closure_ids[idx] - 1];
                    for (0..cap_count) |k| {
                        const cslot = self.findSlot(ci.cap_names[k]) orelse 0;
                        const cv = self.allocVreg();
                        if (cslot != 0) {
                            self.emit(.{ .op = .load_local, .dest = cv, .slot = cslot });
                        } else {
                            self.emit(.{ .op = .const_int, .dest = cv, .imm = 0 });
                        }
                        self.emit(.{ .op = .field_store, .src1 = cl_v, .src2 = cv, .field_offset = @intCast((1 + k) * 8) });
                    }
                }
                return cl_v;
            },
            .try_expr => {
                const val_v = self.genExpr(node.child0);
                const tag_v = self.allocVreg();
                self.emit(.{ .op = .field_access, .dest = tag_v, .src1 = val_v, .field_offset = 0 });
                const zero_v = self.allocVreg();
                self.emit(.{ .op = .const_int, .dest = zero_v, .imm = 0 });
                const is_ok = self.allocVreg();
                self.emit(.{ .op = .cmp_eq, .dest = is_ok, .src1 = tag_v, .src2 = zero_v });
                const ok_blk = self.newBlock();
                const err_blk = self.newBlock();
                self.emit(.{ .op = .cond_jump, .src1 = is_ok, .target_block = ok_blk, .alt_block = err_blk });

                self.cur_block_idx = err_blk;
                self.emitDefersDownTo(1, false);
                self.emit(.{ .op = .ret, .src1 = val_v });

                self.cur_block_idx = ok_blk;
                const payload_v = self.allocVreg();
                self.emit(.{ .op = .field_access, .dest = payload_v, .src1 = val_v, .field_offset = 8 });
                return payload_v;
            },
            .coalesce_expr => {
                const res_slot = self.allocHiddenSlot();
                const lhs_v = self.genExpr(node.child0);
                var is_payload_enum = false;
                if (self.sema_info) |si| {
                    const lty = si.node_types[node.child0];
                    if (lty == .enum_t and self.ast.enum_defs[lty.enum_t].has_payloads) {
                        is_payload_enum = true;
                    }
                }
                const some_blk = self.newBlock();
                const none_blk = self.newBlock();
                const merge_blk = self.newBlock();
                if (is_payload_enum) {
                    const tag_v = self.allocVreg();
                    self.emit(.{ .op = .field_access, .dest = tag_v, .src1 = lhs_v, .field_offset = 0 });
                    const zv = self.allocVreg();
                    self.emit(.{ .op = .const_int, .dest = zv, .imm = 0 });
                    const is_some = self.allocVreg();
                    self.emit(.{ .op = .cmp_eq, .dest = is_some, .src1 = tag_v, .src2 = zv });
                    self.emit(.{ .op = .cond_jump, .src1 = is_some, .target_block = some_blk, .alt_block = none_blk });
                    self.cur_block_idx = some_blk;
                    const pv = self.allocVreg();
                    self.emit(.{ .op = .field_access, .dest = pv, .src1 = lhs_v, .field_offset = 8 });
                    self.emit(.{ .op = .store_local, .src1 = pv, .slot = res_slot });
                    self.emit(.{ .op = .jump, .target_block = merge_blk });
                } else {
                    self.emit(.{ .op = .cond_jump, .src1 = lhs_v, .target_block = some_blk, .alt_block = none_blk });
                    self.cur_block_idx = some_blk;
                    self.emit(.{ .op = .store_local, .src1 = lhs_v, .slot = res_slot });
                    self.emit(.{ .op = .jump, .target_block = merge_blk });
                }
                self.cur_block_idx = none_blk;
                const rhs_v = self.genExpr(node.child1);
                if (!self.blockTerminated(self.cur_block_idx)) {
                    self.emit(.{ .op = .store_local, .src1 = rhs_v, .slot = res_slot });
                    self.emit(.{ .op = .jump, .target_block = merge_blk });
                }
                self.cur_block_idx = merge_blk;
                const out_v = self.allocVreg();
                self.emit(.{ .op = .load_local, .dest = out_v, .slot = res_slot });
                return out_v;
            },
            .map_lit => {
                const is_str_key: i64 = if (self.sema_info) |si| @intCast(si.node_types[idx].map_t & 1) else 0;
                const kk_v = self.allocVreg();
                self.emit(.{ .op = .const_int, .dest = kk_v, .imm = is_str_key });
                var margs: [8]u16 = @splat(0);
                margs[0] = kk_v;
                const map_v = self.allocVreg();
                self.emit(.{ .op = .call_map_new, .dest = map_v, .args = margs, .arg_count = 1 });
                var pair = node.child0;
                while (pair != 0) : (pair = self.ast.nodes[pair].child1) {
                    const pn = self.ast.nodes[pair];
                    const kv = self.genExpr(pn.child0);
                    const vv = self.genExpr(pn.child2);
                    var sargs: [8]u16 = @splat(0);
                    sargs[0] = map_v;
                    sargs[1] = kv;
                    sargs[2] = vv;
                    self.emit(.{ .op = .call_map_set, .dest = 0, .args = sargs, .arg_count = 3 });
                }
                return map_v;
            },
            .list_comp => {
                const cap_v = self.allocVreg();
                self.emit(.{ .op = .const_int, .dest = cap_v, .imm = 16 });
                const esize_v = self.allocVreg();
                self.emit(.{ .op = .const_int, .dest = esize_v, .imm = 8 });
                var nargs: [8]u16 = @splat(0);
                nargs[0] = cap_v;
                nargs[1] = esize_v;
                const out_arr = self.allocVreg();
                self.emit(.{ .op = .call_array_new, .dest = out_arr, .args = nargs, .arg_count = 2 });
                const out_slot = self.allocHiddenSlot();
                self.emit(.{ .op = .store_local, .src1 = out_arr, .slot = out_slot });

                const lvar_name = self.nodeText(idx);
                self.pushScope();
                const var_slot = self.defineLocal(lvar_name);

                if ((node.flags & 2) != 0) {
                    const start_v = self.genExpr(node.child1);
                    const end_v = self.genExpr(node.extra);
                    const end_slot = self.allocHiddenSlot();
                    self.emit(.{ .op = .store_local, .src1 = end_v, .slot = end_slot });
                    self.emit(.{ .op = .store_local, .src1 = start_v, .slot = var_slot });
                    const cond_blk = self.newBlock();
                    const body_blk = self.newBlock();
                    const step_blk = self.newBlock();
                    const after_blk = self.newBlock();
                    self.emit(.{ .op = .jump, .target_block = cond_blk });
                    self.cur_block_idx = cond_blk;
                    const cur_i = self.allocVreg();
                    self.emit(.{ .op = .load_local, .dest = cur_i, .slot = var_slot });
                    const end_l = self.allocVreg();
                    self.emit(.{ .op = .load_local, .dest = end_l, .slot = end_slot });
                    const cmp_v = self.allocVreg();
                    self.emit(.{ .op = if ((node.flags & 1) != 0) .cmp_le else .cmp_lt, .dest = cmp_v, .src1 = cur_i, .src2 = end_l });
                    self.emit(.{ .op = .cond_jump, .src1 = cmp_v, .target_block = body_blk, .alt_block = after_blk });

                    self.cur_block_idx = body_blk;
                    if (node.child2 != 0) {
                        const pv = self.genExpr(node.child2);
                        const push_blk = self.newBlock();
                        self.emit(.{ .op = .cond_jump, .src1 = pv, .target_block = push_blk, .alt_block = step_blk });
                        self.cur_block_idx = push_blk;
                    }
                    const ev = self.genExpr(node.child0);
                    const oa = self.allocVreg();
                    self.emit(.{ .op = .load_local, .dest = oa, .slot = out_slot });
                    var pargs: [8]u16 = @splat(0);
                    pargs[0] = oa;
                    pargs[1] = ev;
                    self.emit(.{ .op = .call_array_push, .dest = 0, .args = pargs, .arg_count = 2 });
                    self.emit(.{ .op = .jump, .target_block = step_blk });

                    self.cur_block_idx = step_blk;
                    const ci2 = self.allocVreg();
                    self.emit(.{ .op = .load_local, .dest = ci2, .slot = var_slot });
                    const one = self.allocVreg();
                    self.emit(.{ .op = .const_int, .dest = one, .imm = 1 });
                    const ni = self.allocVreg();
                    self.emit(.{ .op = .add, .dest = ni, .src1 = ci2, .src2 = one });
                    self.emit(.{ .op = .store_local, .src1 = ni, .slot = var_slot });
                    self.emit(.{ .op = .jump, .target_block = cond_blk });
                    self.cur_block_idx = after_blk;
                } else {
                    const src_arr = self.genExpr(node.child1);
                    const arr_slot = self.allocHiddenSlot();
                    self.emit(.{ .op = .store_local, .src1 = src_arr, .slot = arr_slot });
                    const idx_slot = self.allocHiddenSlot();
                    const zv = self.allocVreg();
                    self.emit(.{ .op = .const_int, .dest = zv, .imm = 0 });
                    self.emit(.{ .op = .store_local, .src1 = zv, .slot = idx_slot });
                    // A string source iterates bytes via the string ops, not
                    // the dynamic-array ops (same routing as genFor).
                    const comp_is_string = if (self.sema_info) |si| si.node_types[node.child1] == .string else false;
                    const comp_fixed_ty = if (self.sema_info) |si| si.node_types[node.child1] else sema_mod.SemaType.unknown;
                    const comp_is_fixed = comp_fixed_ty == .fixed_array;
                    const comp_nested = comp_is_fixed and comp_fixed_ty.fixed_array.elem == .fixed_array;
                    const comp_stride = comp_fixed_ty.fixedElemBytes();
                    if (comp_is_fixed and comp_stride == 0) {
                        self.recordErrorAt(error.InvalidConstruct, node.source_id, node.line, node.col, "nested fixed array element size is unknown (inner length lost); bind the iterable to a typed local first", .{});
                    }
                    const len_v = self.allocVreg();
                    if (comp_is_fixed) {
                        const fl = self.constVregOf(@intCast(comp_fixed_ty.fixed_array.len));
                        self.emit(.{ .op = .copy, .dest = len_v, .src1 = fl });
                    } else {
                        var largs: [8]u16 = @splat(0);
                        largs[0] = src_arr;
                        self.emit(.{ .op = if (comp_is_string) .call_string_len else .call_array_len, .dest = len_v, .args = largs, .arg_count = 1 });
                    }
                    const len_slot = self.allocHiddenSlot();
                    self.emit(.{ .op = .store_local, .src1 = len_v, .slot = len_slot });
                    const cond_blk = self.newBlock();
                    const body_blk = self.newBlock();
                    const step_blk = self.newBlock();
                    const after_blk = self.newBlock();
                    self.emit(.{ .op = .jump, .target_block = cond_blk });
                    self.cur_block_idx = cond_blk;
                    const ci = self.allocVreg();
                    self.emit(.{ .op = .load_local, .dest = ci, .slot = idx_slot });
                    const ll = self.allocVreg();
                    self.emit(.{ .op = .load_local, .dest = ll, .slot = len_slot });
                    const cmp_v = self.allocVreg();
                    self.emit(.{ .op = .cmp_lt, .dest = cmp_v, .src1 = ci, .src2 = ll });
                    self.emit(.{ .op = .cond_jump, .src1 = cmp_v, .target_block = body_blk, .alt_block = after_blk });

                    self.cur_block_idx = body_blk;
                    const sa_l = self.allocVreg();
                    self.emit(.{ .op = .load_local, .dest = sa_l, .slot = arr_slot });
                    const ix_l = self.allocVreg();
                    self.emit(.{ .op = .load_local, .dest = ix_l, .slot = idx_slot });
                    var gargs: [8]u16 = @splat(0);
                    gargs[0] = sa_l;
                    gargs[1] = ix_l;
                    const item_v = self.allocVreg();
                    if (comp_is_fixed) {
                        if (comp_nested) {
                            const sv2 = self.constVregOf(@intCast(comp_stride));
                            const off2 = self.allocVreg();
                            self.emit(.{ .op = .mul, .dest = off2, .src1 = ix_l, .src2 = sv2 });
                            self.emit(.{ .op = .add, .dest = item_v, .src1 = sa_l, .src2 = off2 });
                        } else if (comp_stride == 1) {
                            const ep2 = self.allocVreg();
                            self.emit(.{ .op = .add, .dest = ep2, .src1 = sa_l, .src2 = ix_l });
                            var rargs2: [8]u16 = @splat(0);
                            rargs2[0] = ep2;
                            self.emit(.{ .op = .call_read_byte, .dest = item_v, .args = rargs2, .arg_count = 1 });
                        } else {
                            const three2 = self.constVregOf(3);
                            const off2 = self.allocVreg();
                            self.emit(.{ .op = .shl, .dest = off2, .src1 = ix_l, .src2 = three2 });
                            const ep2 = self.allocVreg();
                            self.emit(.{ .op = .add, .dest = ep2, .src1 = sa_l, .src2 = off2 });
                            self.emit(.{ .op = .deref_load, .dest = item_v, .src1 = ep2 });
                        }
                    } else {
                        self.emit(.{ .op = if (comp_is_string) .call_string_char_at else .call_array_get, .dest = item_v, .args = gargs, .arg_count = 2 });
                    }
                    self.emit(.{ .op = .store_local, .src1 = item_v, .slot = var_slot });
                    if (node.child2 != 0) {
                        const pv = self.genExpr(node.child2);
                        const push_blk = self.newBlock();
                        self.emit(.{ .op = .cond_jump, .src1 = pv, .target_block = push_blk, .alt_block = step_blk });
                        self.cur_block_idx = push_blk;
                    }
                    const ev = self.genExpr(node.child0);
                    const oa = self.allocVreg();
                    self.emit(.{ .op = .load_local, .dest = oa, .slot = out_slot });
                    var pargs: [8]u16 = @splat(0);
                    pargs[0] = oa;
                    pargs[1] = ev;
                    self.emit(.{ .op = .call_array_push, .dest = 0, .args = pargs, .arg_count = 2 });
                    self.emit(.{ .op = .jump, .target_block = step_blk });

                    self.cur_block_idx = step_blk;
                    const ci2 = self.allocVreg();
                    self.emit(.{ .op = .load_local, .dest = ci2, .slot = idx_slot });
                    const one = self.allocVreg();
                    self.emit(.{ .op = .const_int, .dest = one, .imm = 1 });
                    const ni = self.allocVreg();
                    self.emit(.{ .op = .add, .dest = ni, .src1 = ci2, .src2 = one });
                    self.emit(.{ .op = .store_local, .src1 = ni, .slot = idx_slot });
                    self.emit(.{ .op = .jump, .target_block = cond_blk });
                    self.cur_block_idx = after_blk;
                }
                self.popScope();
                const res_v = self.allocVreg();
                self.emit(.{ .op = .load_local, .dest = res_v, .slot = out_slot });
                return res_v;
            },
            .interp_string => {
                const empty_idx = self.mod.addString("");
                var acc_v = self.allocVreg();
                self.emit(.{ .op = .const_str, .dest = acc_v, .str_idx = @intCast(empty_idx), .str_len = 0 });
                var seg = node.child0;
                while (seg != 0) : (seg = self.ast.stmt_chains[seg]) {
                    const sv = self.genExpr(seg);
                    var piece_v = sv;
                    if (self.sema_info) |si| {
                        const sty = si.node_types[seg];
                        if (sty == .string) {
                            piece_v = sv;
                        } else if (sty == .float) {
                            var fargs: [8]u16 = @splat(0);
                            fargs[0] = sv;
                            piece_v = self.allocVreg();
                            self.emit(.{ .op = .call_float_to_string, .dest = piece_v, .args = fargs, .arg_count = 1 });
                        } else if (sty == .bool) {
                            const bs_slot = self.allocHiddenSlot();
                            const t_blk = self.newBlock();
                            const f_blk = self.newBlock();
                            const m_blk = self.newBlock();
                            self.emit(.{ .op = .cond_jump, .src1 = sv, .target_block = t_blk, .alt_block = f_blk });
                            self.cur_block_idx = t_blk;
                            const ts_idx = self.mod.addString("true");
                            const tv = self.allocVreg();
                            self.emit(.{ .op = .const_str, .dest = tv, .str_idx = @intCast(ts_idx), .str_len = 4 });
                            self.emit(.{ .op = .store_local, .src1 = tv, .slot = bs_slot });
                            self.emit(.{ .op = .jump, .target_block = m_blk });
                            self.cur_block_idx = f_blk;
                            const fs_idx = self.mod.addString("false");
                            const fv = self.allocVreg();
                            self.emit(.{ .op = .const_str, .dest = fv, .str_idx = @intCast(fs_idx), .str_len = 5 });
                            self.emit(.{ .op = .store_local, .src1 = fv, .slot = bs_slot });
                            self.emit(.{ .op = .jump, .target_block = m_blk });
                            self.cur_block_idx = m_blk;
                            piece_v = self.allocVreg();
                            self.emit(.{ .op = .load_local, .dest = piece_v, .slot = bs_slot });
                        } else {
                            var iargs: [8]u16 = @splat(0);
                            iargs[0] = sv;
                            piece_v = self.allocVreg();
                            self.emit(.{ .op = .call_int_to_string, .dest = piece_v, .args = iargs, .arg_count = 1 });
                        }
                    }
                    var cargs: [8]u16 = @splat(0);
                    cargs[0] = acc_v;
                    cargs[1] = piece_v;
                    const next_acc = self.allocVreg();
                    self.emit(.{ .op = .call_string_concat, .dest = next_acc, .args = cargs, .arg_count = 2 });
                    acc_v = next_acc;
                }
                return acc_v;
            },
            .spawn_expr => {
                if (node.child0 != 0 and self.ast.nodes[node.child0].kind == .closure_expr) {
                    const cl_ptr = self.genExpr(node.child0);
                    const cl_fi = self.findFnByAstIdx(node.child0) orelse 0;
                    const cfn = &self.mod.fns[cl_fi];
                    const zv = self.allocVreg();
                    self.emit(.{ .op = .const_int, .dest = zv, .imm = 0 });
                    var targs: [8]u16 = @splat(0);
                    targs[0] = zv;
                    targs[1] = cl_ptr;
                    const dest = self.allocVreg();
                    self.emit(.{
                        .op = .call_thread_create,
                        .dest = dest,
                        .args = targs,
                        .arg_count = 2,
                        .fn_name_start = cfn.name_start,
                        .fn_name_len = @intCast(cfn.name_len),
                        .fn_source_id = cfn.source_id,
                        .callee_fn_idx = @intCast(cl_fi),
                    });
                    return dest;
                }
                const sp_fi = self.findFnByAstIdx(idx) orelse 0;
                const sfn = &self.mod.fns[sp_fi];
                const zv = self.allocVreg();
                self.emit(.{ .op = .const_int, .dest = zv, .imm = 0 });
                var targs: [8]u16 = @splat(0);
                targs[0] = zv;
                targs[1] = zv;
                const dest = self.allocVreg();
                self.emit(.{
                    .op = .call_thread_create,
                    .dest = dest,
                    .args = targs,
                    .arg_count = 2,
                    .fn_name_start = sfn.name_start,
                    .fn_name_len = @intCast(sfn.name_len),
                    .fn_source_id = sfn.source_id,
                    .callee_fn_idx = @intCast(sp_fi),
                });
                return dest;
            },
            .simd_expr => {
                // The hint applies to the enclosing function's loop
                // vectorizer (it is function-scoped); the operand's value is
                // unchanged.
                const width: u16 = @intCast(@max(node.int_val, 0));
                if (width > self.curFn().accel.simd_width) self.curFn().accel.simd_width = width;
                return self.genExpr(node.child0);
            },
            .comptime_expr => {
                if (node.child0 != 0) return self.genMatchBody(node.child0);
                const z = self.allocVreg();
                self.emit(.{ .op = .const_int, .dest = z, .imm = 0 });
                return z;
            },
            .array_lit => {
                if (self.sema_info) |si| {
                    const lty = si.node_types[idx];
                    if (lty == .fixed_array and (lty.fixed_array.elem == .fixed_array or (node.flags & 1) == 0)) {
                        return self.genFixedArrayLiteral(idx, lty);
                    }
                }
                if ((node.flags & 1) != 0) {
                    const count: u32 = if (self.sema_info) |si|
                        @intCast(@max(si.const_vals[idx], 1))
                    else
                        1;
                    const base_slot = self.allocMultiSlots(count);
                    const ptr_v = self.allocVreg();
                    self.emit(.{ .op = .alloca, .dest = ptr_v, .slot = base_slot, .imm = @intCast(count * 8) });
                    if (base_slot < self.curFn().local_addr_taken.len) {
                        self.curFn().local_addr_taken[base_slot] = true;
                    }
                    const fill_v = self.genExpr(node.child0);
                    const elem_is_byte = node.elem_type == .u8 or node.elem_type == .i8;
                    self.emitFixedArrayFill(ptr_v, count, fill_v, 0, elem_is_byte);
                    return ptr_v;
                }
                const cap_v = self.allocVreg();
                self.emit(.{ .op = .const_int, .dest = cap_v, .imm = @max(node.int_val, 4) });
                const esize_v = self.allocVreg();
                self.emit(.{ .op = .const_int, .dest = esize_v, .imm = 8 });
                var nargs: [8]u16 = @splat(0);
                nargs[0] = cap_v;
                nargs[1] = esize_v;
                const arr_v = self.allocVreg();
                self.emit(.{ .op = .call_array_new, .dest = arr_v, .args = nargs, .arg_count = 2 });

                var elem = node.child0;
                while (elem != 0) : (elem = self.ast.nodes[elem].child1) {
                    const ev = self.genExpr(self.ast.nodes[elem].child0);
                    var pargs: [8]u16 = @splat(0);
                    pargs[0] = arr_v;
                    pargs[1] = ev;
                    self.emit(.{ .op = .call_array_push, .dest = 0, .args = pargs, .arg_count = 2 });
                }
                return arr_v;
            },
            .struct_init => {
                const sname = self.nodeText(idx);
                if (eql(sname, "string")) {
                    var ptr_v: u16 = 0;
                    var len_v: u16 = 0;
                    var fi = node.child2;
                    while (fi != 0) : (fi = self.ast.nodes[fi].child1) {
                        const fname = self.nodeText(fi);
                        const fval = self.genExpr(self.ast.nodes[fi].child0);
                        if (eql(fname, "ptr")) ptr_v = fval else if (eql(fname, "len")) len_v = fval;
                    }
                    if (len_v != 0) {
                        var sargs: [8]u16 = @splat(0);
                        sargs[0] = ptr_v;
                        sargs[1] = len_v;
                        const dest = self.allocVreg();
                        self.emit(.{ .op = .call_string_new, .dest = dest, .args = sargs, .arg_count = 2 });
                        return dest;
                    }
                    return ptr_v;
                }
                const sc = @min(@as(u32, self.ast.struct_count), @as(u32, @intCast(self.ast.struct_defs.len)));
                var found_si: ?u32 = null;
                if (self.sema_info) |si| {
                    if (si.struct_indices[idx] < sc) found_si = si.struct_indices[idx];
                }
                if (found_si == null) {
                    for (0..sc) |i| {
                        const sd = self.ast.struct_defs[i];
                        if (eql(self.srcText(sd.name_start, sd.name_len, sd.source_id), sname)) {
                            found_si = @intCast(i);
                            break;
                        }
                    }
                }
                const si_idx = found_si orelse {
                    self.recordErrorAt(error.InvalidConstruct, node.source_id, node.line, node.col, "undefined struct '{s}'", .{sname});
                    return 0;
                };
                const sd = self.ast.struct_defs[si_idx];
                const size_v = self.allocVreg();
                self.emit(.{ .op = .const_int, .dest = size_v, .imm = @intCast(@max(sd.total_size, 8)) });
                var margs: [8]u16 = @splat(0);
                margs[0] = size_v;
                const ptr_v = self.allocVreg();
                self.emit(.{ .op = .call_malloc, .dest = ptr_v, .args = margs, .arg_count = 1, .struct_alloc = true });

                var fi = node.child2;
                while (fi != 0) : (fi = self.ast.nodes[fi].child1) {
                    const fn_node = self.ast.nodes[fi];
                    const fval = self.genExpr(fn_node.child0);
                    var offset: u16 = 0;
                    var ftype: parser.TypeTag = .none;
                    var fextra: u32 = 0;
                    var felem_extra: u32 = 0;
                    var df_elem_is_nested = false;
                    const fname = self.nodeText(fi);
                    const fc = @min(sd.field_count, @as(u32, 32));
                    for (0..fc) |k| {
                        const df = sd.fields[k];
                        if (eql(self.srcText(df.name_start, df.name_len, sd.source_id), fname)) {
                            offset = @intCast(df.offset);
                            ftype = df.type_tag;
                            fextra = df.extra;
                            felem_extra = df.elem_extra;
                            df_elem_is_nested = df.elem_type == .fixed_array;
                            break;
                        }
                    }
                    if (self.sema_info) |si| {
                        offset = @intCast(si.field_offsets[fi]);
                    }
                    if (ftype == .fixed_array and fextra > 0) {
                        // A fixed-array field value is a pointer to the array;
                        // storing one 8-byte slot would write that pointer into
                        // element 0 and leave the rest uninitialized. Copy the
                        // whole array (every element is an 8-byte slot).
                        const off_v = self.allocVreg();
                        self.emit(.{ .op = .const_int, .dest = off_v, .imm = offset });
                        const dst_v = self.allocVreg();
                        self.emit(.{ .op = .add, .dest = dst_v, .src1 = ptr_v, .src2 = off_v });
                        const len_v = self.allocVreg();
                        var total_elems: u64 = fextra;
                        if (df_elem_is_nested) total_elems *= @max(felem_extra, 1);
                        self.emit(.{ .op = .const_int, .dest = len_v, .imm = @intCast(total_elems * 8) });
                        var cargs: [8]u16 = @splat(0);
                        cargs[0] = dst_v;
                        cargs[1] = fval;
                        cargs[2] = len_v;
                        self.emit(.{ .op = .call_memcpy, .dest = dst_v, .args = cargs, .arg_count = 3 });
                    } else {
                        self.emit(.{ .op = .field_store, .src1 = ptr_v, .src2 = fval, .field_offset = offset });
                    }
                }
                return ptr_v;
            },
            .field_access => {
                if ((node.flags & 1) != 0) {
                    const base_v = self.genExpr(node.child0);
                    const off: u16 = @intCast(@as(u32, @intCast(node.int_val)) * 8);
                    const v = self.allocVreg();
                    self.emit(.{ .op = .field_access, .dest = v, .src1 = base_v, .field_offset = off });
                    return v;
                }
                if (self.sema_info) |si| {
                    if (si.is_ptr_prop[idx]) {
                        return self.genExpr(node.child0);
                    }
                    if (si.is_len_prop[idx]) {
                        const base_v = self.genExpr(node.child0);
                        const bty = si.node_types[node.child0];
                        var largs: [8]u16 = @splat(0);
                        largs[0] = base_v;
                        const dest = self.allocVreg();
                        const op: IROp = if (bty == .string) .call_string_len else if (bty == .map_t) .call_map_len else .call_array_len;
                        self.emit(.{ .op = op, .dest = dest, .args = largs, .arg_count = 1 });
                        return dest;
                    }
                    if (si.enum_def_idx[idx] > 0) {
                        const ei = si.enum_def_idx[idx] - 1;
                        const vi = si.enum_variant_idx[idx];
                        return self.allocEnumVariant(ei, vi, &.{});
                    }
                }
                const base_v = self.genExpr(node.child0);
                const off: u16 = @intCast(self.resolveFieldOffset(idx));
                // An aggregate field is an lvalue, not a scalar: `s.a[i]`,
                // `s.a.len` and passing `s.a` as an array all need the field's
                // ADDRESS. Loading 8 bytes here returned a[0]'s value instead,
                // which only worked by accident when the field sat at offset 0
                // (and faulted in the VM for non-zero bases).
                const fty = if (self.sema_info) |si| si.node_types[idx] else sema_mod.SemaType.unknown;
                if (fty == .fixed_array) {
                    const off_v = self.allocVreg();
                    self.emit(.{ .op = .const_int, .dest = off_v, .imm = off });
                    const pv = self.allocVreg();
                    self.emit(.{ .op = .add, .dest = pv, .src1 = base_v, .src2 = off_v });
                    return pv;
                }
                const v = self.allocVreg();
                self.emit(.{ .op = .field_access, .dest = v, .src1 = base_v, .field_offset = off });
                return v;
            },
            .index_expr => {
                const arr_v = self.genExpr(node.child0);
                const idx_v = self.genExpr(node.child1);
                if (self.sema_info) |si| {
                    const bty = si.node_types[node.child0];
                    if (bty == .map_t) {
                        var gargs: [8]u16 = @splat(0);
                        gargs[0] = arr_v;
                        gargs[1] = idx_v;
                        const v = self.allocVreg();
                        self.emit(.{ .op = .call_map_get, .dest = v, .args = gargs, .arg_count = 2 });
                        return v;
                    }
                    if (bty == .string) {
                        var sargs: [8]u16 = @splat(0);
                        sargs[0] = arr_v;
                        sargs[1] = idx_v;
                        const v = self.allocVreg();
                        self.emit(.{ .op = .call_string_char_at, .dest = v, .args = sargs, .arg_count = 2 });
                        return v;
                    }
                }
                if (self.sema_info) |si| {
                    if (si.node_types[idx] == .fixed_array) {
                        // Nested row access `m[i]`: the result is an
                        // aggregate address (base + i*stride), not a
                        // loaded scalar — a further index or a row
                        // assignment operates on it in place.
                        self.emitFixedArrayBoundsCheck(idx, idx_v);
                        const stride = si.node_types[node.child0].fixedElemBytes();
                        if (stride == 0) {
                            self.recordErrorAt(error.InvalidConstruct, node.source_id, node.line, node.col, "nested fixed array element size is unknown (inner length lost); bind the row to a typed local first", .{});
                            return 0;
                        }
                        const sv = self.constVregOf(@intCast(stride));
                        const off = self.allocVreg();
                        self.emit(.{ .op = .mul, .dest = off, .src1 = idx_v, .src2 = sv });
                        const ep = self.allocVreg();
                        self.emit(.{ .op = .add, .dest = ep, .src1 = arr_v, .src2 = off });
                        return ep;
                    }
                }
                if (self.isContiguousIndexed(idx)) {
                    self.emitFixedArrayBoundsCheck(idx, idx_v);
                    self.emitPtrIndexGuard(idx_v, 1);
                    const is_byte = self.isByteIndexed(idx);
                    if (is_byte) {
                        const ep = self.allocVreg();
                        self.emit(.{ .op = .add, .dest = ep, .src1 = arr_v, .src2 = idx_v });
                        const v = self.allocVreg();
                        var rargs: [8]u16 = @splat(0);
                        rargs[0] = ep;
                        self.emit(.{ .op = .call_read_byte, .dest = v, .args = rargs, .arg_count = 1 });
                        return v;
                    }
                    const three = self.allocVreg();
                    self.emit(.{ .op = .const_int, .dest = three, .imm = 3 });
                    const off = self.allocVreg();
                    self.emit(.{ .op = .shl, .dest = off, .src1 = idx_v, .src2 = three });
                    const ep = self.allocVreg();
                    self.emit(.{ .op = .add, .dest = ep, .src1 = arr_v, .src2 = off });
                    const v = self.allocVreg();
                    self.emit(.{ .op = .deref_load, .dest = v, .src1 = ep });
                    return v;
                } else {
                    var gargs: [8]u16 = @splat(0);
                    gargs[0] = arr_v;
                    gargs[1] = idx_v;
                    const v = self.allocVreg();
                    self.emit(.{ .op = .call_array_get, .dest = v, .args = gargs, .arg_count = 2 });
                    return v;
                }
            },
            .slice_expr => return self.genSlice(idx),
            .addr_of => {
                const sub = self.ast.nodes[node.child0];
                if (sub.kind == .identifier) {
                    const name = self.nodeText(node.child0);
                    const slot = self.findSlot(name) orelse {
                        self.recordErrorAt(error.UndefinedVariable, sub.source_id, sub.line, sub.col, "undefined variable '{s}'", .{name});
                        return 0;
                    };
                    // A struct VALUE is represented by a pointer to its heap
                    // block, so `&s` must yield that block pointer, not the
                    // address of the stack slot holding it: callees receive
                    // `*S` and dereference it directly (`p.x = ...`). Taking
                    // the slot address corrupted the caller's frame (all
                    // backends) and only looked right when the callee never
                    // wrote through the pointer.
                    // Fixed arrays are represented the same way as struct
                    // values: the slot holds a pointer to the aggregate, so
                    // `&a` must yield that pointer, not the address of the
                    // slot (which is a pointer-to-pointer and corrupts the
                    // frame when the callee writes through it).
                    const is_aggregate_value = if (self.sema_info) |si|
                        si.node_types[node.child0] == .struct_t or si.node_types[node.child0] == .fixed_array
                    else
                        false;
                    if (!is_aggregate_value and slot < self.curFn().local_addr_taken.len) {
                        self.curFn().local_addr_taken[slot] = true;
                    }
                    const v = self.allocVreg();
                    if (is_aggregate_value) {
                        self.emit(.{ .op = .load_local, .dest = v, .slot = slot });
                    } else {
                        self.emit(.{ .op = .addr_of, .dest = v, .slot = slot });
                    }
                    return v;
                } else if (sub.kind == .field_access) {
                    const base_v = self.genExpr(sub.child0);
                    const off: i64 = @intCast(self.resolveFieldOffset(node.child0));
                    const off_v = self.allocVreg();
                    self.emit(.{ .op = .const_int, .dest = off_v, .imm = off });
                    const v = self.allocVreg();
                    self.emit(.{ .op = .add, .dest = v, .src1 = base_v, .src2 = off_v });
                    return v;
                } else if (sub.kind == .index_expr) {
                    const arr_v = self.genExpr(sub.child0);
                    const idx_v = self.genExpr(sub.child1);
                    self.emitFixedArrayBoundsCheck(node.child0, idx_v);
                    if (self.sema_info) |si| {
                        if (si.node_types[node.child0] == .fixed_array) {
                            const stride = si.node_types[sub.child0].fixedElemBytes();
                            if (stride == 0) {
                                self.recordErrorAt(error.InvalidConstruct, sub.source_id, sub.line, sub.col, "nested fixed array element size is unknown (inner length lost); bind the row to a typed local first", .{});
                                return 0;
                            }
                            const sv = self.constVregOf(@intCast(stride));
                            const off = self.allocVreg();
                            self.emit(.{ .op = .mul, .dest = off, .src1 = idx_v, .src2 = sv });
                            const v = self.allocVreg();
                            self.emit(.{ .op = .add, .dest = v, .src1 = arr_v, .src2 = off });
                            return v;
                        }
                    }
                    const is_byte = self.isByteIndexed(node.child0);
                    if (is_byte) {
                        const v = self.allocVreg();
                        self.emit(.{ .op = .add, .dest = v, .src1 = arr_v, .src2 = idx_v });
                        return v;
                    }
                    const three = self.allocVreg();
                    self.emit(.{ .op = .const_int, .dest = three, .imm = 3 });
                    const byte_off = self.allocVreg();
                    self.emit(.{ .op = .shl, .dest = byte_off, .src1 = idx_v, .src2 = three });
                    const v = self.allocVreg();
                    self.emit(.{ .op = .add, .dest = v, .src1 = arr_v, .src2 = byte_off });
                    return v;
                } else if (sub.kind == .deref) {
                    return self.genExpr(sub.child0);
                }
                self.recordErrorAt(error.InvalidConstruct, node.source_id, node.line, node.col, "cannot take address of non-lvalue", .{});
                return 0;
            },
            .deref => {
                const ptr_v = self.genExpr(node.child0);
                const v = self.allocVreg();
                self.emit(.{ .op = .deref_load, .dest = v, .src1 = ptr_v });
                return v;
            },
            .call_expr => return self.genCall(idx),
            .scoped_access => {
                if (self.sema_info) |si| {
                    if (si.enum_def_idx[idx] > 0) {
                        const ei = si.enum_def_idx[idx] - 1;
                        const vi = si.enum_variant_idx[idx];
                        var pargs: [8]u16 = undefined;
                        var pc: usize = 0;
                        var ai = node.child2;
                        while (ai != 0 and pc < 8) : ({
                            ai = self.ast.nodes[ai].child1;
                            pc += 1;
                        }) {
                            pargs[pc] = self.genExpr(self.ast.nodes[ai].child0);
                        }
                        return self.allocEnumVariant(ei, vi, pargs[0..pc]);
                    }
                }
                return self.genMethodCall(idx);
            },
            .method_call => return self.genMethodCall(idx),
            else => return 0,
        }
    }

    fn genMethodCall(self: *IRGen, idx: u32) u16 {
        const node = self.ast.nodes[idx];
        const si = self.sema_info orelse {
            self.recordErrorAt(error.InvalidConstruct, node.source_id, node.line, node.col, "method call requires semantic resolution", .{});
            return 0;
        };
        const target_ast = si.method_fn_nodes[idx];
        if (target_ast == 0) {
            const mname = self.nodeText(idx);
            const recv_ty = si.node_types[node.child0];
            if (recv_ty == .dyn_trait) {
                const recv_v = self.genExpr(node.child0);
                const obj_v = self.allocVreg();
                self.emit(.{ .op = .field_access, .dest = obj_v, .src1 = recv_v, .field_offset = 0 });
                const mi: u16 = @intCast(si.field_offsets[idx]);
                const fn_v = self.allocVreg();
                self.emit(.{ .op = .field_access, .dest = fn_v, .src1 = recv_v, .field_offset = (1 + mi) * 8 });
                var args: [8]u16 = @splat(0);
                args[0] = obj_v;
                var ac: u8 = 1;
                var ai = node.child2;
                while (ai != 0) : (ai = self.ast.nodes[ai].child1) {
                    if (ac >= 8) {
                        self.recordErrorAt(error.TooManyArgs, node.source_id, node.line, node.col, "method call exceeds 8 arguments", .{});
                        return 0;
                    }
                    args[ac] = self.genExpr(self.ast.nodes[ai].child0);
                    ac += 1;
                }
                const dest = self.allocVreg();
                self.emit(.{ .op = .call_indirect, .dest = dest, .src1 = fn_v, .args = args, .arg_count = ac });
                return dest;
            }
            if (recv_ty == .enum_t) {
                const recv_v = self.genExpr(node.child0);
                const tag_v = self.allocVreg();
                self.emit(.{ .op = .field_access, .dest = tag_v, .src1 = recv_v, .field_offset = 0 });
                if (eql(mname, "is_some") or eql(mname, "is_ok")) {
                    const zv = self.allocVreg();
                    self.emit(.{ .op = .const_int, .dest = zv, .imm = 0 });
                    const dv = self.allocVreg();
                    self.emit(.{ .op = .cmp_eq, .dest = dv, .src1 = tag_v, .src2 = zv });
                    return dv;
                }
                if (eql(mname, "is_none") or eql(mname, "is_err")) {
                    const ov = self.allocVreg();
                    self.emit(.{ .op = .const_int, .dest = ov, .imm = 1 });
                    const dv = self.allocVreg();
                    self.emit(.{ .op = .cmp_eq, .dest = dv, .src1 = tag_v, .src2 = ov });
                    return dv;
                }
                if (eql(mname, "unwrap")) {
                    const zv = self.allocVreg();
                    self.emit(.{ .op = .const_int, .dest = zv, .imm = 0 });
                    const ok_v = self.allocVreg();
                    self.emit(.{ .op = .cmp_eq, .dest = ok_v, .src1 = tag_v, .src2 = zv });
                    const ok_blk = self.newBlock();
                    const trap_blk = self.newBlock();
                    self.emit(.{ .op = .cond_jump, .src1 = ok_v, .target_block = ok_blk, .alt_block = trap_blk });
                    self.cur_block_idx = trap_blk;
                    self.emit(.{ .op = .unreachable_trap });
                    self.cur_block_idx = ok_blk;
                    const pv = self.allocVreg();
                    self.emit(.{ .op = .field_access, .dest = pv, .src1 = recv_v, .field_offset = 8 });
                    return pv;
                }
                if (eql(mname, "unwrap_or")) {
                    const res_slot = self.allocHiddenSlot();
                    const def_v = if (node.child2 != 0) self.genExpr(self.ast.nodes[node.child2].child0) else blk: {
                        const z = self.allocVreg();
                        self.emit(.{ .op = .const_int, .dest = z, .imm = 0 });
                        break :blk z;
                    };
                    const zv = self.allocVreg();
                    self.emit(.{ .op = .const_int, .dest = zv, .imm = 0 });
                    const ok_v = self.allocVreg();
                    self.emit(.{ .op = .cmp_eq, .dest = ok_v, .src1 = tag_v, .src2 = zv });
                    const ok_blk = self.newBlock();
                    const def_blk = self.newBlock();
                    const merge_blk = self.newBlock();
                    self.emit(.{ .op = .cond_jump, .src1 = ok_v, .target_block = ok_blk, .alt_block = def_blk });
                    self.cur_block_idx = ok_blk;
                    const pv = self.allocVreg();
                    self.emit(.{ .op = .field_access, .dest = pv, .src1 = recv_v, .field_offset = 8 });
                    self.emit(.{ .op = .store_local, .src1 = pv, .slot = res_slot });
                    self.emit(.{ .op = .jump, .target_block = merge_blk });
                    self.cur_block_idx = def_blk;
                    self.emit(.{ .op = .store_local, .src1 = def_v, .slot = res_slot });
                    self.emit(.{ .op = .jump, .target_block = merge_blk });
                    self.cur_block_idx = merge_blk;
                    const out_v = self.allocVreg();
                    self.emit(.{ .op = .load_local, .dest = out_v, .slot = res_slot });
                    return out_v;
                }
            }
            if (recv_ty == .tuple_t and eql(mname, "wait")) {
                // Tuple field 0 is the stream channel, field 1 the thread id.
                const recv_v = self.genExpr(node.child0);
                const chan_v = self.allocVreg();
                self.emit(.{ .op = .field_access, .dest = chan_v, .src1 = recv_v, .field_offset = 0 });
                var rargs: [8]u16 = @splat(0);
                rargs[0] = chan_v;
                const val_v = self.allocVreg();
                self.emit(.{ .op = .call_chan_recv, .dest = val_v, .args = rargs, .arg_count = 1 });
                const tid_v = self.allocVreg();
                self.emit(.{ .op = .field_access, .dest = tid_v, .src1 = recv_v, .field_offset = 8 });
                var jargs: [8]u16 = @splat(0);
                jargs[0] = tid_v;
                self.emit(.{ .op = .call_thread_join, .dest = 0, .args = jargs, .arg_count = 1 });
                return val_v;
            }
            if (recv_ty == .chan_t and eql(mname, "wait")) {
                const recv_v = self.genExpr(node.child0);
                var cargs: [8]u16 = @splat(0);
                cargs[0] = recv_v;
                const cv = self.allocVreg();
                self.emit(.{ .op = .call_chan_recv, .dest = cv, .args = cargs, .arg_count = 1 });
                return cv;
            }
            if (recv_ty == .array) {
                const recv_v = self.genExpr(node.child0);
                if (eql(mname, "len")) {
                    var largs: [8]u16 = @splat(0);
                    largs[0] = recv_v;
                    const dv = self.allocVreg();
                    self.emit(.{ .op = .call_array_len, .dest = dv, .args = largs, .arg_count = 1 });
                    return dv;
                }
                if (eql(mname, "push") and node.child2 != 0) {
                    const ev = self.genExpr(self.ast.nodes[node.child2].child0);
                    var pargs: [8]u16 = @splat(0);
                    pargs[0] = recv_v;
                    pargs[1] = ev;
                    self.emit(.{ .op = .call_array_push, .dest = 0, .args = pargs, .arg_count = 2 });
                    const dv = self.allocVreg();
                    self.emit(.{ .op = .const_int, .dest = dv, .imm = 0 });
                    return dv;
                }
            }
        }
        const callee_fi = self.findFnByAstIdx(target_ast) orelse {
            self.recordErrorAt(error.UndefinedFunctionCall, node.source_id, node.line, node.col, "unresolved method '{s}'", .{self.nodeText(idx)});
            return 0;
        };
        const target_fn = &self.mod.fns[callee_fi];

        var args: [8]u16 = @splat(0);
        var ac: u8 = 0;

        const is_static = (node.kind == .scoped_access) or
            (node.kind == .method_call and self.ast.nodes[node.child0].kind == .identifier and self.findSlot(self.nodeText(node.child0)) == null);
        if (!is_static) {
            args[0] = self.genExpr(node.child0);
            ac = 1;
        }
        var ai = node.child2;
        while (ai != 0) : (ai = self.ast.nodes[ai].child1) {
            if (ac >= 8) {
                self.recordErrorAt(error.TooManyArgs, node.source_id, node.line, node.col, "method call exceeds 8 arguments", .{});
                return 0;
            }
            args[ac] = self.genExpr(self.ast.nodes[ai].child0);
            ac += 1;
        }
        const dest = self.allocVreg();
        self.emit(.{
            .op = .call,
            .dest = dest,
            .fn_name_start = target_fn.name_start,
            .fn_name_len = @intCast(target_fn.name_len),
            .fn_source_id = target_fn.source_id,
            .callee_fn_idx = @intCast(callee_fi),
            .args = args,
            .arg_count = ac,
        });
        return dest;
    }

    fn genLogicalAnd(self: *IRGen, lhs_idx: u32, rhs_idx: u32) u16 {
        const res_slot = self.allocHiddenSlot();
        const lhs_v = self.genExpr(lhs_idx);
        const rhs_blk = self.newBlock();
        const false_blk = self.newBlock();
        const merge_blk = self.newBlock();

        self.emit(.{ .op = .cond_jump, .src1 = lhs_v, .target_block = rhs_blk, .alt_block = false_blk });

        self.cur_block_idx = rhs_blk;
        const rhs_v = self.genExpr(rhs_idx);
        const zero = self.allocVreg();
        self.emit(.{ .op = .const_int, .dest = zero, .imm = 0 });
        const norm_v = self.allocVreg();
        self.emit(.{ .op = .cmp_ne, .dest = norm_v, .src1 = rhs_v, .src2 = zero });
        self.emit(.{ .op = .store_local, .src1 = norm_v, .slot = res_slot });
        self.emit(.{ .op = .jump, .target_block = merge_blk });

        self.cur_block_idx = false_blk;
        const fz = self.allocVreg();
        self.emit(.{ .op = .const_int, .dest = fz, .imm = 0 });
        self.emit(.{ .op = .store_local, .src1 = fz, .slot = res_slot });
        self.emit(.{ .op = .jump, .target_block = merge_blk });

        self.cur_block_idx = merge_blk;
        const res_v = self.allocVreg();
        self.emit(.{ .op = .load_local, .dest = res_v, .slot = res_slot });
        return res_v;
    }

    fn genLogicalOr(self: *IRGen, lhs_idx: u32, rhs_idx: u32) u16 {
        const res_slot = self.allocHiddenSlot();
        const lhs_v = self.genExpr(lhs_idx);
        const true_blk = self.newBlock();
        const rhs_blk = self.newBlock();
        const merge_blk = self.newBlock();

        self.emit(.{ .op = .cond_jump, .src1 = lhs_v, .target_block = true_blk, .alt_block = rhs_blk });

        self.cur_block_idx = true_blk;
        const one = self.allocVreg();
        self.emit(.{ .op = .const_int, .dest = one, .imm = 1 });
        self.emit(.{ .op = .store_local, .src1 = one, .slot = res_slot });
        self.emit(.{ .op = .jump, .target_block = merge_blk });

        self.cur_block_idx = rhs_blk;
        const rhs_v = self.genExpr(rhs_idx);
        const zero = self.allocVreg();
        self.emit(.{ .op = .const_int, .dest = zero, .imm = 0 });
        const norm_v = self.allocVreg();
        self.emit(.{ .op = .cmp_ne, .dest = norm_v, .src1 = rhs_v, .src2 = zero });
        self.emit(.{ .op = .store_local, .src1 = norm_v, .slot = res_slot });
        self.emit(.{ .op = .jump, .target_block = merge_blk });

        self.cur_block_idx = merge_blk;
        const res_v = self.allocVreg();
        self.emit(.{ .op = .load_local, .dest = res_v, .slot = res_slot });
        return res_v;
    }

    fn emitClosureCall(self: *IRGen, fn_ptr: u16, uargs: []const u16) u16 {
        const code_addr = self.allocVreg();
        self.emit(.{ .op = .field_access, .dest = code_addr, .src1 = fn_ptr, .field_offset = 0 });
        var iargs: [8]u16 = @splat(0);
        iargs[0] = fn_ptr;
        const cnt = @min(uargs.len, 7);
        for (0..cnt) |k| iargs[1 + k] = uargs[k];
        const dest = self.allocVreg();
        self.emit(.{
            .op = .call_indirect,
            .dest = dest,
            .src1 = code_addr,
            .args = iargs,
            .arg_count = @intCast(1 + cnt),
        });
        return dest;
    }

    fn genPower(self: *IRGen, base: u16, exponent: u16) u16 {
        const zero = self.intConst(0);
        const one = self.intConst(1);
        const nonnegative = self.intBinary(.cmp_ge, exponent, zero);
        const init_block = self.newBlock();
        const trap_block = self.newBlock();
        self.emit(.{ .op = .cond_jump, .src1 = nonnegative, .target_block = init_block, .alt_block = trap_block });
        self.cur_block_idx = trap_block;
        self.emit(.{ .op = .unreachable_trap });
        self.cur_block_idx = init_block;
        const result_slot = self.allocHiddenSlot();
        const base_slot = self.allocHiddenSlot();
        const exponent_slot = self.allocHiddenSlot();
        self.emit(.{ .op = .store_local, .src1 = one, .slot = result_slot });
        self.emit(.{ .op = .store_local, .src1 = base, .slot = base_slot });
        self.emit(.{ .op = .store_local, .src1 = exponent, .slot = exponent_slot });
        const cond_block = self.newBlock();
        const body_block = self.newBlock();
        const multiply_block = self.newBlock();
        const step_block = self.newBlock();
        const done_block = self.newBlock();
        self.emit(.{ .op = .jump, .target_block = cond_block });
        self.cur_block_idx = cond_block;
        const e = self.allocVreg();
        self.emit(.{ .op = .load_local, .dest = e, .slot = exponent_slot });
        const active = self.intBinary(.cmp_ne, e, zero);
        self.emit(.{ .op = .cond_jump, .src1 = active, .target_block = body_block, .alt_block = done_block });
        self.cur_block_idx = body_block;
        const b = self.allocVreg();
        self.emit(.{ .op = .load_local, .dest = b, .slot = base_slot });
        const odd = self.intBinary(.bit_and, e, one);
        self.emit(.{ .op = .cond_jump, .src1 = odd, .target_block = multiply_block, .alt_block = step_block });
        self.cur_block_idx = multiply_block;
        const r = self.allocVreg();
        self.emit(.{ .op = .load_local, .dest = r, .slot = result_slot });
        const product = self.intBinary(.mul, r, b);
        self.emit(.{ .op = .store_local, .src1 = product, .slot = result_slot });
        self.emit(.{ .op = .jump, .target_block = step_block });
        self.cur_block_idx = step_block;
        const squared = self.intBinary(.mul, b, b);
        const half = self.intBinary(.ushr, e, one);
        self.emit(.{ .op = .store_local, .src1 = squared, .slot = base_slot });
        self.emit(.{ .op = .store_local, .src1 = half, .slot = exponent_slot });
        self.emit(.{ .op = .jump, .target_block = cond_block });
        self.cur_block_idx = done_block;
        const result = self.allocVreg();
        self.emit(.{ .op = .load_local, .dest = result, .slot = result_slot });
        return result;
    }

    fn intConst(self: *IRGen, value: i64) u16 {
        const dest = self.allocVreg();
        self.emit(.{ .op = .const_int, .dest = dest, .imm = value });
        return dest;
    }

    fn intBinary(self: *IRGen, op: IROp, a: u16, b: u16) u16 {
        const dest = self.allocVreg();
        self.emit(.{ .op = op, .dest = dest, .src1 = a, .src2 = b });
        return dest;
    }

    // Lower integer intrinsics to existing portable IR, keeping semantics shared
    // by all backends. Arguments have already been evaluated exactly once.
    fn genIntegerIntrinsic(self: *IRGen, name: []const u8, args: [8]u16) u16 {
        const a = args[0];
        const b = args[1];
        if (eql(name, "@wrapping_add")) return self.intBinary(.add, a, b);
        if (eql(name, "@wrapping_sub")) return self.intBinary(.sub, a, b);
        if (eql(name, "@wrapping_mul")) return self.intBinary(.mul, a, b);
        const zero = self.intConst(0);
        const one = self.intConst(1);
        if (eql(name, "@signum")) {
            const positive = self.intBinary(.cmp_gt, a, zero);
            const negative = self.intBinary(.cmp_lt, a, zero);
            return self.intBinary(.sub, positive, negative);
        }
        if (eql(name, "@is_power_of_two")) {
            const positive = self.intBinary(.cmp_gt, a, zero);
            const prev = self.intBinary(.sub, a, one);
            const bits = self.intBinary(.bit_and, a, prev);
            const single = self.intBinary(.cmp_eq, bits, zero);
            return self.intBinary(.bit_and, positive, single);
        }
        if (eql(name, "@rotl") or eql(name, "@rotr")) {
            const mask = self.intConst(63);
            const count = self.intBinary(.bit_and, b, mask);
            const neg_count = self.intBinary(.sub, zero, count);
            // Mask the complementary count too: never emit a shift by 64.
            const complement = self.intBinary(.bit_and, neg_count, mask);
            const left = self.intBinary(.shl, a, if (eql(name, "@rotl")) count else complement);
            const right = self.intBinary(.ushr, a, if (eql(name, "@rotl")) complement else count);
            return self.intBinary(.bit_or, left, right);
        }
        // Reverse bits in six stages, swapping adjacent 1/2/4/8/16/32-bit groups.
        var value = a;
        inline for (.{
            .{ @as(i64, 1), @as(i64, 0x5555555555555555) },
            .{ @as(i64, 2), @as(i64, 0x3333333333333333) },
            .{ @as(i64, 4), @as(i64, 0x0f0f0f0f0f0f0f0f) },
            .{ @as(i64, 8), @as(i64, 0x00ff00ff00ff00ff) },
            .{ @as(i64, 16), @as(i64, 0x0000ffff0000ffff) },
            .{ @as(i64, 32), @as(i64, 0x00000000ffffffff) },
        }) |stage| {
            const shift = self.intConst(stage[0]);
            const mask = self.intConst(stage[1]);
            const right = self.intBinary(.bit_and, self.intBinary(.ushr, value, shift), mask);
            const left = self.intBinary(.shl, self.intBinary(.bit_and, value, mask), shift);
            value = self.intBinary(.bit_or, left, right);
        }
        return value;
    }

    // Rounds an f64 value to a narrow IEEE-style float format, branchlessly,
    // with round-to-nearest-even, correct subnormals and overflow clamping.
    //   frac        stored fraction bits (bf16 7, f16 10, fp8 3)
    //   min_e       f64 exponent field of the smallest normal (bf16 897 =
    //               2^-126, f16 1009 = 2^-14, fp8 1016 = 2^-7)
    //   ovf_bits    magnitude at which the format overflows
    //   ovf_value   bit pattern written on overflow (inf, or max finite for
    //               e4m3fn which saturates)
    // Inf/NaN inputs keep their original bits.
    fn genFloatFormatRound(self: *IRGen, src_v: u16, frac: i64, min_e: i64, ovf_bits: i64, ovf_value: i64) u16 {
        const SIGN: i64 = @bitCast(@as(u64, 0x8000000000000000));
        const ABS: i64 = 0x7FFFFFFFFFFFFFFF;
        var bit_args: [8]u16 = @splat(0);
        const bits_v = self.allocVreg();
        bit_args[0] = src_v;
        self.emit(.{ .op = .f64_to_bits, .dest = bits_v, .args = bit_args, .arg_count = 1 });
        bit_args = @splat(0);

        const sign_mask = self.constI64(SIGN);
        const sign_v = self.allocVreg();
        self.emit(.{ .op = .bit_and, .dest = sign_v, .src1 = bits_v, .src2 = sign_mask });
        const abs_mask = self.constI64(ABS);
        const abs_v = self.allocVreg();
        self.emit(.{ .op = .bit_and, .dest = abs_v, .src1 = bits_v, .src2 = abs_mask });
        const sh52 = self.constI64(52);
        const e_field = self.allocVreg();
        self.emit(.{ .op = .shr, .dest = e_field, .src1 = abs_v, .src2 = sh52 });

        // e_eff = max(e_field, min_e)  (subnormal granularity clamp)
        const min_e_v = self.constI64(min_e);
        const diff = self.allocVreg();
        self.emit(.{ .op = .sub, .dest = diff, .src1 = e_field, .src2 = min_e_v });
        const sh63 = self.constI64(63);
        const neg_mask = self.allocVreg();
        self.emit(.{ .op = .shr, .dest = neg_mask, .src1 = diff, .src2 = sh63 });
        const masked = self.allocVreg();
        self.emit(.{ .op = .bit_and, .dest = masked, .src1 = diff, .src2 = neg_mask });
        const e_eff = self.allocVreg();
        self.emit(.{ .op = .sub, .dest = e_eff, .src1 = e_field, .src2 = masked });

        // ulp = 2^(e_eff - frac);  q = round(x / ulp);  res = q * ulp
        const frac_v = self.constI64(frac);
        const e_ulp = self.allocVreg();
        self.emit(.{ .op = .sub, .dest = e_ulp, .src1 = e_eff, .src2 = frac_v });
        const ulp_bits = self.allocVreg();
        self.emit(.{ .op = .shl, .dest = ulp_bits, .src1 = e_ulp, .src2 = sh52 });
        bit_args[0] = ulp_bits;
        const ulp = self.allocVreg();
        self.emit(.{ .op = .f64_from_bits, .dest = ulp, .args = bit_args, .arg_count = 1 });
        // |x| / ulp is exact (a power-of-two scale) and small (below 2^12),
        // so the magic-number trick rounds to nearest-even in hardware:
        // (z + 2^52) - 2^52 rounds at the integer position with RNE.
        var fabs_args: [8]u16 = @splat(0);
        fabs_args[0] = src_v;
        const ax = self.allocVreg();
        self.emit(.{ .op = .call_fabs, .dest = ax, .args = fabs_args, .arg_count = 1 });
        const scaled = self.allocVreg();
        self.emit(.{ .op = .fdiv, .dest = scaled, .src1 = ax, .src2 = ulp });
        const magic_v = self.allocVreg();
        self.emit(.{ .op = .const_int, .dest = magic_v, .imm = 0x4330000000000000 }); // 2^52
        const t1 = self.allocVreg();
        self.emit(.{ .op = .fadd, .dest = t1, .src1 = scaled, .src2 = magic_v });
        const q = self.allocVreg();
        self.emit(.{ .op = .fsub, .dest = q, .src1 = t1, .src2 = magic_v });
        const res = self.allocVreg();
        self.emit(.{ .op = .fmul, .dest = res, .src1 = q, .src2 = ulp });

        bit_args[0] = res;
        const res_bits = self.allocVreg();
        self.emit(.{ .op = .f64_to_bits, .dest = res_bits, .args = bit_args, .arg_count = 1 });
        const mag = self.allocVreg();
        self.emit(.{ .op = .bit_and, .dest = mag, .src1 = res_bits, .src2 = abs_mask });

        // Overflow clamp: mag >= ovf_bits -> ovf_value (branchless select).
        const ovf_bits_v = self.constI64(ovf_bits);
        const d2 = self.allocVreg();
        self.emit(.{ .op = .sub, .dest = d2, .src1 = mag, .src2 = ovf_bits_v });
        const m2 = self.allocVreg();
        self.emit(.{ .op = .shr, .dest = m2, .src1 = d2, .src2 = sh63 });
        const not_m2 = self.allocVreg();
        self.emit(.{ .op = .bit_not, .dest = not_m2, .src1 = m2 });
        const keep = self.allocVreg();
        self.emit(.{ .op = .bit_and, .dest = keep, .src1 = mag, .src2 = m2 });
        const ovf_v = self.constI64(ovf_value);
        const sat = self.allocVreg();
        self.emit(.{ .op = .bit_and, .dest = sat, .src1 = ovf_v, .src2 = not_m2 });
        const mag2 = self.allocVreg();
        self.emit(.{ .op = .bit_or, .dest = mag2, .src1 = keep, .src2 = sat });

        // Inf/NaN keep the original bits: eq_mask = (e_field == 2047).
        const all_ones = self.constI64(2047);
        const d3 = self.allocVreg();
        self.emit(.{ .op = .sub, .dest = d3, .src1 = e_field, .src2 = all_ones });
        const zero = self.constI64(0);
        const nd3 = self.allocVreg();
        self.emit(.{ .op = .sub, .dest = nd3, .src1 = zero, .src2 = d3 });
        const or3 = self.allocVreg();
        self.emit(.{ .op = .bit_or, .dest = or3, .src1 = d3, .src2 = nd3 });
        const shr3 = self.allocVreg();
        self.emit(.{ .op = .shr, .dest = shr3, .src1 = or3, .src2 = sh63 });
        const eq_mask = self.allocVreg();
        self.emit(.{ .op = .bit_not, .dest = eq_mask, .src1 = shr3 });

        const rounded = self.allocVreg();
        self.emit(.{ .op = .bit_or, .dest = rounded, .src1 = sign_v, .src2 = mag2 });
        const keep_special = self.allocVreg();
        self.emit(.{ .op = .bit_and, .dest = keep_special, .src1 = bits_v, .src2 = eq_mask });
        const not_eq = self.allocVreg();
        self.emit(.{ .op = .bit_not, .dest = not_eq, .src1 = eq_mask });
        const keep_round = self.allocVreg();
        self.emit(.{ .op = .bit_and, .dest = keep_round, .src1 = rounded, .src2 = not_eq });
        const final_bits = self.allocVreg();
        self.emit(.{ .op = .bit_or, .dest = final_bits, .src1 = keep_round, .src2 = keep_special });
        bit_args[0] = final_bits;
        const out_v = self.allocVreg();
        self.emit(.{ .op = .f64_from_bits, .dest = out_v, .args = bit_args, .arg_count = 1 });
        return out_v;
    }

    // Materializes an i64 constant as a vreg.
    fn constI64(self: *IRGen, value: i64) u16 {
        const v = self.allocVreg();
        self.emit(.{ .op = .const_int, .dest = v, .imm = value });
        return v;
    }


    // Address of element i of an aggregate value (fixed array / @Vector).
    // Byte-element arrays are byte-addressed (matching index_expr's
    // isByteIndexed path); every other element occupies one 8-byte slot.
    fn genElemPtr(self: *IRGen, base: u16, i: u32, is_byte: bool) u16 {
        const off_v = self.allocVreg();
        self.emit(.{ .op = .const_int, .dest = off_v, .imm = if (is_byte) @as(i64, i) else @as(i64, i) * 8 });
        const p = self.allocVreg();
        self.emit(.{ .op = .add, .dest = p, .src1 = base, .src2 = off_v });
        return p;
    }

    fn genElemLoad(self: *IRGen, base: u16, i: u32, is_byte: bool) u16 {
        const p = self.genElemPtr(base, i, is_byte);
        const v = self.allocVreg();
        if (is_byte) {
            var a: [8]u16 = @splat(0);
            a[0] = p;
            self.emit(.{ .op = .call_read_byte, .dest = v, .args = a, .arg_count = 1 });
        } else {
            self.emit(.{ .op = .deref_load, .dest = v, .src1 = p });
        }
        return v;
    }

    fn genElemStore(self: *IRGen, base: u16, i: u32, val: u16, is_byte: bool) void {
        const p = self.genElemPtr(base, i, is_byte);
        if (is_byte) {
            var a: [8]u16 = @splat(0);
            a[0] = p;
            a[1] = val;
            self.emit(.{ .op = .call_write_byte, .args = a, .arg_count = 2 });
        } else {
            self.emit(.{ .op = .deref_store, .src1 = p, .src2 = val });
        }
    }

    // Elementwise a OP b for fixed arrays: one scalar IR op per lane into a
    // fresh stack array of the same shape.
    fn genVecBinOp(self: *IRGen, node: ASTNode, op: TokenKind) u16 {
        const si = self.sema_info.?;
        const ty = si.node_types[node.child0];
        const count: u32 = @max(ty.fixed_array.len, 1);
        const elem = ty.fixed_array.elem;
        const lhs_v = self.genExpr(node.child0);
        const rhs_v = self.genExpr(node.child1);
        const base_slot = self.allocMultiSlots(count);
        const res_v = self.allocVreg();
        self.emit(.{ .op = .alloca, .dest = res_v, .slot = base_slot, .imm = @intCast(count * 8) });
        if (base_slot < self.curFn().local_addr_taken.len) self.curFn().local_addr_taken[base_slot] = true;
        const is_byte = elem == .u8 or elem == .i8;
        const is_flt = elem.isFloat();
        const is_uns = elem.isUnsigned();
        var i: u32 = 0;
        while (i < count) : (i += 1) {
            const lv = self.genElemLoad(lhs_v, i, is_byte);
            const rv = self.genElemLoad(rhs_v, i, is_byte);
            const out_v = self.allocVreg();
            if (is_flt) {
                const fop: IROp = switch (op) {
                    .plus => .fadd,
                    .minus => .fsub,
                    .star => .fmul,
                    .slash => .fdiv,
                    else => .fadd,
                };
                self.emit(.{ .op = fop, .dest = out_v, .src1 = lv, .src2 = rv });
            } else {
                const iop: IROp = switch (op) {
                    .plus => .add,
                    .minus => .sub,
                    .star => .mul,
                    .slash => if (is_uns) .udiv else .div,
                    else => .add,
                };
                self.emit(.{ .op = iop, .dest = out_v, .src1 = lv, .src2 = rv });
            }
            self.genElemStore(res_v, i, out_v, is_byte);
        }
        return res_v;
    }

    // @mulAdd(a, b, c) elementwise: out = a*b + c on fixed arrays.
    fn genVecMulAdd(self: *IRGen, a_v: u16, b_v: u16, c_v: u16, ty: sema_mod.SemaType) u16 {
        const count: u32 = @max(ty.fixed_array.len, 1);
        const elem = ty.fixed_array.elem;
        const base_slot = self.allocMultiSlots(count);
        const res_v = self.allocVreg();
        self.emit(.{ .op = .alloca, .dest = res_v, .slot = base_slot, .imm = @intCast(count * 8) });
        if (base_slot < self.curFn().local_addr_taken.len) self.curFn().local_addr_taken[base_slot] = true;
        const is_byte = elem == .u8 or elem == .i8;
        const is_flt = elem.isFloat();
        var i: u32 = 0;
        while (i < count) : (i += 1) {
            const av = self.genElemLoad(a_v, i, is_byte);
            const bv = self.genElemLoad(b_v, i, is_byte);
            const cv = self.genElemLoad(c_v, i, is_byte);
            const prod = self.allocVreg();
            const sum = self.allocVreg();
            if (is_flt) {
                self.emit(.{ .op = .fmul, .dest = prod, .src1 = av, .src2 = bv });
                self.emit(.{ .op = .fadd, .dest = sum, .src1 = prod, .src2 = cv });
            } else {
                self.emit(.{ .op = .mul, .dest = prod, .src1 = av, .src2 = bv });
                self.emit(.{ .op = .add, .dest = sum, .src1 = prod, .src2 = cv });
            }
            self.genElemStore(res_v, i, sum, is_byte);
        }
        return res_v;
    }

    fn genCall(self: *IRGen, idx: u32) u16 {
        const node = self.ast.nodes[idx];
        const name_node = self.ast.nodes[node.child0];
        const name = self.nodeText(node.child0);

        var args: [8]u16 = @splat(0);
        var arg_nodes: [8]u32 = @splat(0);
        var ac: u8 = 0;
        var ai = node.child2;
        while (ai != 0) : (ai = self.ast.nodes[ai].child1) {
            if (ac >= 8) {
                self.recordErrorAt(error.TooManyArgs, node.source_id, node.line, node.col, "too many arguments in call to '{s}'", .{name});
                return 0;
            }
            arg_nodes[ac] = self.ast.nodes[ai].child0;
            args[ac] = self.genExpr(arg_nodes[ac]);
            ac += 1;
        }

        if (name_node.kind == .identifier and self.findSlot(name) == null) {
            if (eql(name, "term_size") or eql(name, "@term_size")) {
                const dest = self.allocVreg();
                self.emit(.{ .op = .call_term_size, .dest = dest });
                return dest;
            }
            if (eql(name, "set_raw_mode") or eql(name, "@set_raw_mode")) {
                self.emit(.{ .op = .call_set_raw_mode, .dest = 0, .args = args, .arg_count = ac });
                return 0;
            }
            if (eql(name, "read_key") or eql(name, "@read_key")) {
                const dest = self.allocVreg();
                self.emit(.{ .op = .call_read_key, .dest = dest });
                return dest;
            }
            if (sema_mod.isIntegerIntrinsic(name)) return self.genIntegerIntrinsic(name, args);
            if (eql(name, "@target_os")) {
                const dv = self.allocVreg();
                self.emit(.{ .op = .const_int, .dest = dv, .imm = @backingInt(self.target.os) });
                return dv;
            }
            if (eql(name, "@target_arch")) {
                const dv = self.allocVreg();
                self.emit(.{ .op = .const_int, .dest = dv, .imm = @backingInt(self.target.arch) });
                return dv;
            }
            if (eql(name, "@target_ptr_bits")) {
                const dv = self.allocVreg();
                self.emit(.{ .op = .const_int, .dest = dv, .imm = @as(i64, self.target.arch.ptrSize()) * 8 });
                return dv;
            }
            if (eql(name, "@panic") and ac >= 1) {
                var largs: [8]u16 = @splat(0);
                largs[0] = args[0];
                const len_v = self.allocVreg();
                self.emit(.{ .op = .call_string_len, .dest = len_v, .args = largs, .arg_count = 1 });
                const fd_v = self.allocVreg();
                self.emit(.{ .op = .const_int, .dest = fd_v, .imm = 2 });
                var wargs: [8]u16 = @splat(0);
                wargs[0] = fd_v;
                wargs[1] = args[0];
                wargs[2] = len_v;
                self.emit(.{ .op = .call_write, .dest = 0, .args = wargs, .arg_count = 3 });
                const nl_idx = self.mod.addString("\n");
                const nl_v = self.allocVreg();
                self.emit(.{ .op = .const_str, .dest = nl_v, .str_idx = @intCast(nl_idx), .str_len = 1 });
                const one_v = self.allocVreg();
                self.emit(.{ .op = .const_int, .dest = one_v, .imm = 1 });
                wargs[1] = nl_v;
                wargs[2] = one_v;
                self.emit(.{ .op = .call_write, .dest = 0, .args = wargs, .arg_count = 3 });
                self.emit(.{ .op = .unreachable_trap });
                return 0;
            }
            if (eql(name, "@thread_create")) {
                var fn_start: u32 = 0;
                var fn_len: u16 = 0;
                var fn_sid: u16 = 0;
                if (node.child2 != 0) {
                    const first_arg_node = self.ast.nodes[self.ast.nodes[node.child2].child0];
                    if (first_arg_node.kind == .string_literal) {
                        fn_start = first_arg_node.text_start;
                        fn_len = @intCast(first_arg_node.text_len);
                        fn_sid = @intCast(first_arg_node.source_id);
                    }
                }
                const dest = self.allocVreg();
                self.emit(.{
                    .op = .call_thread_create,
                    .dest = dest,
                    .args = args,
                    .arg_count = ac,
                    .fn_name_start = fn_start,
                    .fn_name_len = fn_len,
                    .fn_source_id = fn_sid,
                });
                return dest;
            }

            if ((eql(name, "@min") or eql(name, "@max")) and ac == 2) {
                const is_flt = if (self.sema_info) |si| si.is_float_op[idx] else false;
                const res_slot = self.allocHiddenSlot();
                const cmp_v = self.allocVreg();
                const op_cmp: IROp = if (eql(name, "@min"))
                    (if (is_flt) .fcmp_lt else .cmp_lt)
                else
                    (if (is_flt) .fcmp_gt else .cmp_gt);
                self.emit(.{ .op = op_cmp, .dest = cmp_v, .src1 = args[0], .src2 = args[1] });
                const tb = self.newBlock();
                const fb = self.newBlock();
                const mb = self.newBlock();
                self.emit(.{ .op = .cond_jump, .src1 = cmp_v, .target_block = tb, .alt_block = fb });
                self.cur_block_idx = tb;
                self.emit(.{ .op = .store_local, .src1 = args[0], .slot = res_slot });
                self.emit(.{ .op = .jump, .target_block = mb });
                self.cur_block_idx = fb;
                self.emit(.{ .op = .store_local, .src1 = args[1], .slot = res_slot });
                self.emit(.{ .op = .jump, .target_block = mb });
                self.cur_block_idx = mb;
                const rv = self.allocVreg();
                self.emit(.{ .op = .load_local, .dest = rv, .slot = res_slot });
                return rv;
            }

            if (eql(name, "@clamp") and ac == 3) {
                const is_flt = if (self.sema_info) |si| si.is_float_op[idx] else false;
                const res_slot = self.allocHiddenSlot();
                self.emit(.{ .op = .store_local, .src1 = args[0], .slot = res_slot });
                const lt_op: IROp = if (is_flt) .fcmp_lt else .cmp_lt;
                const gt_op: IROp = if (is_flt) .fcmp_gt else .cmp_gt;
                const c1 = self.allocVreg();
                self.emit(.{ .op = lt_op, .dest = c1, .src1 = args[0], .src2 = args[1] });
                const b_lo = self.newBlock();
                const b_chk_hi = self.newBlock();
                const b_hi = self.newBlock();
                const b_done = self.newBlock();
                self.emit(.{ .op = .cond_jump, .src1 = c1, .target_block = b_lo, .alt_block = b_chk_hi });
                self.cur_block_idx = b_lo;
                self.emit(.{ .op = .store_local, .src1 = args[1], .slot = res_slot });
                self.emit(.{ .op = .jump, .target_block = b_done });
                self.cur_block_idx = b_chk_hi;
                const c2 = self.allocVreg();
                self.emit(.{ .op = gt_op, .dest = c2, .src1 = args[0], .src2 = args[2] });
                self.emit(.{ .op = .cond_jump, .src1 = c2, .target_block = b_hi, .alt_block = b_done });
                self.cur_block_idx = b_hi;
                self.emit(.{ .op = .store_local, .src1 = args[2], .slot = res_slot });
                self.emit(.{ .op = .jump, .target_block = b_done });
                self.cur_block_idx = b_done;
                const rv = self.allocVreg();
                self.emit(.{ .op = .load_local, .dest = rv, .slot = res_slot });
                return rv;
            }

            if (eql(name, "@array_map") and ac == 2) {
                const cap_v = self.allocVreg();
                self.emit(.{ .op = .const_int, .dest = cap_v, .imm = 16 });
                const es_v = self.allocVreg();
                self.emit(.{ .op = .const_int, .dest = es_v, .imm = 8 });
                var nargs: [8]u16 = @splat(0);
                nargs[0] = cap_v;
                nargs[1] = es_v;
                const out_arr = self.allocVreg();
                self.emit(.{ .op = .call_array_new, .dest = out_arr, .args = nargs, .arg_count = 2 });
                const out_slot = self.allocHiddenSlot();
                self.emit(.{ .op = .store_local, .src1 = out_arr, .slot = out_slot });
                const arr_slot = self.allocHiddenSlot();
                self.emit(.{ .op = .store_local, .src1 = args[0], .slot = arr_slot });
                const fn_slot = self.allocHiddenSlot();
                self.emit(.{ .op = .store_local, .src1 = args[1], .slot = fn_slot });
                var largs: [8]u16 = @splat(0);
                largs[0] = args[0];
                const len_v = self.allocVreg();
                self.emit(.{ .op = .call_array_len, .dest = len_v, .args = largs, .arg_count = 1 });
                const len_slot = self.allocHiddenSlot();
                self.emit(.{ .op = .store_local, .src1 = len_v, .slot = len_slot });
                const idx_slot = self.allocHiddenSlot();
                const zv = self.allocVreg();
                self.emit(.{ .op = .const_int, .dest = zv, .imm = 0 });
                self.emit(.{ .op = .store_local, .src1 = zv, .slot = idx_slot });
                const cond_blk = self.newBlock();
                const body_blk = self.newBlock();
                const after_blk = self.newBlock();
                self.emit(.{ .op = .jump, .target_block = cond_blk });
                self.cur_block_idx = cond_blk;
                const ci = self.allocVreg();
                self.emit(.{ .op = .load_local, .dest = ci, .slot = idx_slot });
                const ll = self.allocVreg();
                self.emit(.{ .op = .load_local, .dest = ll, .slot = len_slot });
                const cmp_v = self.allocVreg();
                self.emit(.{ .op = .cmp_lt, .dest = cmp_v, .src1 = ci, .src2 = ll });
                self.emit(.{ .op = .cond_jump, .src1 = cmp_v, .target_block = body_blk, .alt_block = after_blk });
                self.cur_block_idx = body_blk;
                const al = self.allocVreg();
                self.emit(.{ .op = .load_local, .dest = al, .slot = arr_slot });
                const il = self.allocVreg();
                self.emit(.{ .op = .load_local, .dest = il, .slot = idx_slot });
                var gargs: [8]u16 = @splat(0);
                gargs[0] = al;
                gargs[1] = il;
                const elem_v = self.allocVreg();
                self.emit(.{ .op = .call_array_get, .dest = elem_v, .args = gargs, .arg_count = 2 });
                const fl = self.allocVreg();
                self.emit(.{ .op = .load_local, .dest = fl, .slot = fn_slot });
                const mapped_v = self.emitClosureCall(fl, &.{elem_v});
                const ol = self.allocVreg();
                self.emit(.{ .op = .load_local, .dest = ol, .slot = out_slot });
                var pargs: [8]u16 = @splat(0);
                pargs[0] = ol;
                pargs[1] = mapped_v;
                self.emit(.{ .op = .call_array_push, .dest = 0, .args = pargs, .arg_count = 2 });
                const one = self.allocVreg();
                self.emit(.{ .op = .const_int, .dest = one, .imm = 1 });
                const il2 = self.allocVreg();
                self.emit(.{ .op = .load_local, .dest = il2, .slot = idx_slot });
                const ni = self.allocVreg();
                self.emit(.{ .op = .add, .dest = ni, .src1 = il2, .src2 = one });
                self.emit(.{ .op = .store_local, .src1 = ni, .slot = idx_slot });
                self.emit(.{ .op = .jump, .target_block = cond_blk });
                self.cur_block_idx = after_blk;
                const res_v = self.allocVreg();
                self.emit(.{ .op = .load_local, .dest = res_v, .slot = out_slot });
                return res_v;
            }

            if (eql(name, "@array_filter") and ac == 2) {
                const cap_v = self.allocVreg();
                self.emit(.{ .op = .const_int, .dest = cap_v, .imm = 16 });
                const es_v = self.allocVreg();
                self.emit(.{ .op = .const_int, .dest = es_v, .imm = 8 });
                var nargs: [8]u16 = @splat(0);
                nargs[0] = cap_v;
                nargs[1] = es_v;
                const out_arr = self.allocVreg();
                self.emit(.{ .op = .call_array_new, .dest = out_arr, .args = nargs, .arg_count = 2 });
                const out_slot = self.allocHiddenSlot();
                self.emit(.{ .op = .store_local, .src1 = out_arr, .slot = out_slot });
                const arr_slot = self.allocHiddenSlot();
                self.emit(.{ .op = .store_local, .src1 = args[0], .slot = arr_slot });
                const fn_slot = self.allocHiddenSlot();
                self.emit(.{ .op = .store_local, .src1 = args[1], .slot = fn_slot });
                var largs: [8]u16 = @splat(0);
                largs[0] = args[0];
                const len_v = self.allocVreg();
                self.emit(.{ .op = .call_array_len, .dest = len_v, .args = largs, .arg_count = 1 });
                const len_slot = self.allocHiddenSlot();
                self.emit(.{ .op = .store_local, .src1 = len_v, .slot = len_slot });
                const idx_slot = self.allocHiddenSlot();
                const zv = self.allocVreg();
                self.emit(.{ .op = .const_int, .dest = zv, .imm = 0 });
                self.emit(.{ .op = .store_local, .src1 = zv, .slot = idx_slot });
                const cond_blk = self.newBlock();
                const body_blk = self.newBlock();
                const push_blk = self.newBlock();
                const step_blk = self.newBlock();
                const after_blk = self.newBlock();
                self.emit(.{ .op = .jump, .target_block = cond_blk });
                self.cur_block_idx = cond_blk;
                const ci = self.allocVreg();
                self.emit(.{ .op = .load_local, .dest = ci, .slot = idx_slot });
                const ll = self.allocVreg();
                self.emit(.{ .op = .load_local, .dest = ll, .slot = len_slot });
                const cmp_v = self.allocVreg();
                self.emit(.{ .op = .cmp_lt, .dest = cmp_v, .src1 = ci, .src2 = ll });
                self.emit(.{ .op = .cond_jump, .src1 = cmp_v, .target_block = body_blk, .alt_block = after_blk });
                self.cur_block_idx = body_blk;
                const al = self.allocVreg();
                self.emit(.{ .op = .load_local, .dest = al, .slot = arr_slot });
                const il = self.allocVreg();
                self.emit(.{ .op = .load_local, .dest = il, .slot = idx_slot });
                var gargs: [8]u16 = @splat(0);
                gargs[0] = al;
                gargs[1] = il;
                const elem_v = self.allocVreg();
                self.emit(.{ .op = .call_array_get, .dest = elem_v, .args = gargs, .arg_count = 2 });
                const elem_slot = self.allocHiddenSlot();
                self.emit(.{ .op = .store_local, .src1 = elem_v, .slot = elem_slot });
                const fl = self.allocVreg();
                self.emit(.{ .op = .load_local, .dest = fl, .slot = fn_slot });
                const keep_v = self.emitClosureCall(fl, &.{elem_v});
                self.emit(.{ .op = .cond_jump, .src1 = keep_v, .target_block = push_blk, .alt_block = step_blk });
                self.cur_block_idx = push_blk;
                const ol = self.allocVreg();
                self.emit(.{ .op = .load_local, .dest = ol, .slot = out_slot });
                const el2 = self.allocVreg();
                self.emit(.{ .op = .load_local, .dest = el2, .slot = elem_slot });
                var pargs: [8]u16 = @splat(0);
                pargs[0] = ol;
                pargs[1] = el2;
                self.emit(.{ .op = .call_array_push, .dest = 0, .args = pargs, .arg_count = 2 });
                self.emit(.{ .op = .jump, .target_block = step_blk });
                self.cur_block_idx = step_blk;
                const one = self.allocVreg();
                self.emit(.{ .op = .const_int, .dest = one, .imm = 1 });
                const il2 = self.allocVreg();
                self.emit(.{ .op = .load_local, .dest = il2, .slot = idx_slot });
                const ni = self.allocVreg();
                self.emit(.{ .op = .add, .dest = ni, .src1 = il2, .src2 = one });
                self.emit(.{ .op = .store_local, .src1 = ni, .slot = idx_slot });
                self.emit(.{ .op = .jump, .target_block = cond_blk });
                self.cur_block_idx = after_blk;
                const res_v = self.allocVreg();
                self.emit(.{ .op = .load_local, .dest = res_v, .slot = out_slot });
                return res_v;
            }

            if (eql(name, "@array_reduce") and ac == 3) {
                const arr_slot = self.allocHiddenSlot();
                self.emit(.{ .op = .store_local, .src1 = args[0], .slot = arr_slot });
                const acc_slot = self.allocHiddenSlot();
                self.emit(.{ .op = .store_local, .src1 = args[1], .slot = acc_slot });
                const fn_slot = self.allocHiddenSlot();
                self.emit(.{ .op = .store_local, .src1 = args[2], .slot = fn_slot });
                var largs: [8]u16 = @splat(0);
                largs[0] = args[0];
                const len_v = self.allocVreg();
                self.emit(.{ .op = .call_array_len, .dest = len_v, .args = largs, .arg_count = 1 });
                const len_slot = self.allocHiddenSlot();
                self.emit(.{ .op = .store_local, .src1 = len_v, .slot = len_slot });
                const idx_slot = self.allocHiddenSlot();
                const zv = self.allocVreg();
                self.emit(.{ .op = .const_int, .dest = zv, .imm = 0 });
                self.emit(.{ .op = .store_local, .src1 = zv, .slot = idx_slot });
                const cond_blk = self.newBlock();
                const body_blk = self.newBlock();
                const after_blk = self.newBlock();
                self.emit(.{ .op = .jump, .target_block = cond_blk });
                self.cur_block_idx = cond_blk;
                const ci = self.allocVreg();
                self.emit(.{ .op = .load_local, .dest = ci, .slot = idx_slot });
                const ll = self.allocVreg();
                self.emit(.{ .op = .load_local, .dest = ll, .slot = len_slot });
                const cmp_v = self.allocVreg();
                self.emit(.{ .op = .cmp_lt, .dest = cmp_v, .src1 = ci, .src2 = ll });
                self.emit(.{ .op = .cond_jump, .src1 = cmp_v, .target_block = body_blk, .alt_block = after_blk });
                self.cur_block_idx = body_blk;
                const al = self.allocVreg();
                self.emit(.{ .op = .load_local, .dest = al, .slot = arr_slot });
                const il = self.allocVreg();
                self.emit(.{ .op = .load_local, .dest = il, .slot = idx_slot });
                var gargs: [8]u16 = @splat(0);
                gargs[0] = al;
                gargs[1] = il;
                const elem_v = self.allocVreg();
                self.emit(.{ .op = .call_array_get, .dest = elem_v, .args = gargs, .arg_count = 2 });
                const acl = self.allocVreg();
                self.emit(.{ .op = .load_local, .dest = acl, .slot = acc_slot });
                const fl = self.allocVreg();
                self.emit(.{ .op = .load_local, .dest = fl, .slot = fn_slot });
                const next_acc = self.emitClosureCall(fl, &.{ acl, elem_v });
                self.emit(.{ .op = .store_local, .src1 = next_acc, .slot = acc_slot });
                const one = self.allocVreg();
                self.emit(.{ .op = .const_int, .dest = one, .imm = 1 });
                const il2 = self.allocVreg();
                self.emit(.{ .op = .load_local, .dest = il2, .slot = idx_slot });
                const ni = self.allocVreg();
                self.emit(.{ .op = .add, .dest = ni, .src1 = il2, .src2 = one });
                self.emit(.{ .op = .store_local, .src1 = ni, .slot = idx_slot });
                self.emit(.{ .op = .jump, .target_block = cond_blk });
                self.cur_block_idx = after_blk;
                const res_v = self.allocVreg();
                self.emit(.{ .op = .load_local, .dest = res_v, .slot = acc_slot });
                return res_v;
            }

            if (eql(name, "@map_new") and ac == 0) {
                const zv = self.allocVreg();
                self.emit(.{ .op = .const_int, .dest = zv, .imm = 0 });
                args[0] = zv;
                ac = 1;
            }
            if (eql(name, "@chan_new") and ac == 0) {
                const cv = self.allocVreg();
                self.emit(.{ .op = .const_int, .dest = cv, .imm = 64 });
                args[0] = cv;
                ac = 1;
            }

            if (eql(name, "@floatFromInt") and ac == 1) {
                // Target is f64 (Zig infers it from context; use `as` for f32).
                const src_ty = if (self.sema_info) |si| si.node_types[arg_nodes[0]] else sema_mod.SemaType.i64_t;
                const dv = self.allocVreg();
                self.emit(.{ .op = if (src_ty.isUnsigned()) .uitof else .itof, .dest = dv, .src1 = args[0] });
                return dv;
            }
            if (eql(name, "@intFromFloat") and ac == 1) {
                const dv = self.allocVreg();
                self.emit(.{ .op = .ftoi, .dest = dv, .src1 = args[0] });
                return dv;
            }
            if (eql(name, "@intCast") and ac == 1) {
                // i64 is the widest integer; narrower targets use `as`.
                return args[0];
            }
            if (eql(name, "@bitCast") and ac == 1) {
                // f64 <-> i64 reinterpretation of the 8-byte slot.
                const src_ty = if (self.sema_info) |si| si.node_types[arg_nodes[0]] else sema_mod.SemaType.i64_t;
                var ba: [8]u16 = @splat(0);
                ba[0] = args[0];
                const dv = self.allocVreg();
                if (src_ty == .float) {
                    self.emit(.{ .op = .f64_to_bits, .dest = dv, .args = ba, .arg_count = 1 });
                } else {
                    self.emit(.{ .op = .f64_from_bits, .dest = dv, .args = ba, .arg_count = 1 });
                }
                return dv;
            }
            if (eql(name, "@mulAdd") and ac == 3) {
                const ty = if (self.sema_info) |si| si.node_types[arg_nodes[0]] else sema_mod.SemaType.unknown;
                if (ty == .fixed_array) {
                    return self.genVecMulAdd(args[0], args[1], args[2], ty);
                }
            }

            const builtin_op: ?IROp = if (eql(name, "printInt"))
                .call_print_int
            else if (eql(name, "printFloat"))
                .call_print_float
            else if (eql(name, "printlnFloat"))
                .call_println_float
            else if (eql(name, "@float_to_string"))
                .call_float_to_string
            else if (eql(name, "@string_to_float"))
                .call_string_to_float
            else if (eql(name, "@sqrt"))
                .call_sqrt
            else if (eql(name, "@fmin"))
                .call_fmin
            else if (eql(name, "@fmax"))
                .call_fmax
            else if (eql(name, "@vec_axpy"))
                .call_vec_axpy
            else if (eql(name, "@vec_dot"))
                .call_vec_dot
            else if (eql(name, "@fabs"))
                .call_fabs
            else if (eql(name, "@floor"))
                .call_floor
            else if (eql(name, "@ceil"))
                .call_ceil
            else if (eql(name, "@round"))
                .call_round
            else if (eql(name, "@sin"))
                .call_sin
            else if (eql(name, "@cos"))
                .call_cos
            else if (eql(name, "@popcount"))
                .call_popcount
            else if (eql(name, "@clz"))
                .call_clz
            else if (eql(name, "@ctz"))
                .call_ctz
            else if (eql(name, "@bswap"))
                .call_bswap
            else if (eql(name, "@atomic_add"))
                .call_atomic_add
            else if (eql(name, "@atomic_cas"))
                .call_atomic_cas
            else if (eql(name, "@map_new"))
                .call_map_new
            else if (eql(name, "@map_set"))
                .call_map_set
            else if (eql(name, "@map_get"))
                .call_map_get
            else if (eql(name, "@map_has"))
                .call_map_has
            else if (eql(name, "@map_del"))
                .call_map_del
            else if (eql(name, "@map_len"))
                .call_map_len
            else if (eql(name, "@map_free"))
                .call_map_free
            else if (eql(name, "@chan_new"))
                .call_chan_new
            else if (eql(name, "@chan_send"))
                .call_chan_send
            else if (eql(name, "@chan_recv"))
                .call_chan_recv
            else if (eql(name, "@chan_close"))
                .call_chan_close
            else if (eql(name, "@assert"))
                .call_assert
            else if (eql(name, "@assert_eq"))
                .call_assert_eq
            else if (eql(name, "@random_u64"))
                .call_random_u64
            else if (eql(name, "@random_bytes"))
                .call_random_bytes
            else if (eql(name, "@secure_zero"))
                .call_secure_zero
            else if (eql(name, "@f64_to_bits"))
                .f64_to_bits
            else if (eql(name, "@f64_from_bits"))
                .f64_from_bits
            else if (eql(name, "@register_region"))
                .register_region
            else if (eql(name, "@unregister_region"))
                .unregister_region
            else if (eql(name, "@gemm_f64"))
                .gemm_f64
            else if (eql(name, "@vnni_dot_u8_i8"))
                .call_vnni_dot
            else if (eql(name, "@wgmma_m64n32k16_f32_f16"))
                .call_wgmma_mma
            else if (eql(name, "@cluster_sync"))
                .call_cluster_sync
            else if (eql(name, "@dsmem_map"))
                .call_dsmem_map
            else if (eql(name, "@dsmem_store_f32"))
                .call_dsmem_store_f32
            else if (eql(name, "@dsmem_load_f32"))
                .call_dsmem_load_f32
            else if (eql(name, "@ce_head_f64"))
                .ce_head_f64
            else if (eql(name, "@swiglu_fwd_f64"))
                .swiglu_fwd_f64
            else if (eql(name, "@swiglu_bwd_f64"))
                .swiglu_bwd_f64
            else if (eql(name, "@dwconv1d_fwd_f64"))
                .dwconv1d_fwd_f64
            else if (eql(name, "@dwconv1d_bwd_f64"))
                .dwconv1d_bwd_f64
            else if (eql(name, "@win_attn_fwd_f64"))
                .win_attn_fwd_f64
            else if (eql(name, "@win_attn_bwd_f64"))
                .win_attn_bwd_f64
            else if (eql(name, "@const_time_eq"))
                .call_const_time_eq
            else if (eql(name, "@checked_add"))
                .call_checked_add
            else if (eql(name, "@checked_sub"))
                .call_checked_sub
            else if (eql(name, "@checked_mul"))
                .call_checked_mul
            else if (eql(name, "@getenv"))
                .call_getenv
            else if (eql(name, "@sleep_ms"))
                .call_sleep_ms
            else if (eql(name, "@read_u8") or eql(name, "@read_byte"))
                .call_read_byte
            else if (eql(name, "@write_u8") or eql(name, "@write_byte"))
                .call_write_byte
            else if (eql(name, "@read_u32"))
                .call_read_u32
            else if (eql(name, "@write_u32"))
                .call_write_u32
            else if (eql(name, "@read_u64"))
                .call_read_u64
            else if (eql(name, "@write_u64"))
                .call_write_u64
            else if (eql(name, "print") or eql(name, "@print"))
                .call_print
            else if (eql(name, "println") or eql(name, "@println"))
                .call_println
            else if (eql(name, "exit") or eql(name, "@exit"))
                .call_exit
            else if (eql(name, "@panic"))
                .call_panic
            else if (eql(name, "@syscall"))
                .call_syscall
            else if (eql(name, "@memcpy"))
                .call_memcpy
            else if (eql(name, "@memset"))
                .call_memset
            else if (eql(name, "@sha256"))
                .call_sha256
            else if (eql(name, "@malloc") or eql(name, "@alloc"))
                .call_malloc
            else if (eql(name, "@free"))
                .call_free
            else if (eql(name, "@ptr_add"))
                .call_ptr_add
            else if (eql(name, "@array_new"))
                .call_array_new
            else if (eql(name, "@array_push"))
                .call_array_push
            else if (eql(name, "@array_get"))
                .call_array_get
            else if (eql(name, "@array_set"))
                .call_array_set
            else if (eql(name, "@array_len"))
                .call_array_len
            else if (eql(name, "@array_free"))
                .call_array_free
            else if (eql(name, "@string_new"))
                .call_string_new
            else if (eql(name, "@string_len"))
                .call_string_len
            else if (eql(name, "@string_sub"))
                .call_string_sub
            else if (eql(name, "@string_slice"))
                .call_string_slice
            else if (eql(name, "@string_char_at"))
                .call_string_char_at
            else if (eql(name, "@string_eq"))
                .call_string_eq
            else if (eql(name, "@string_concat"))
                .call_string_concat
            else if (eql(name, "@string_split"))
                .call_string_split
            else if (eql(name, "@int_to_string"))
                .call_int_to_string
            else if (eql(name, "@string_to_int"))
                .call_string_to_int
            else if (eql(name, "@open"))
                .call_open
            else if (eql(name, "@read"))
                .call_read
            else if (eql(name, "@write"))
                .call_write
            else if (eql(name, "@pread"))
                .call_pread
            else if (eql(name, "@pwrite"))
                .call_pwrite
            else if (eql(name, "@lseek"))
                .call_lseek
            else if (eql(name, "@close"))
                .call_close
            else if (eql(name, "@unlink"))
                .call_unlink
            else if (eql(name, "@mkdir"))
                .call_mkdir
            else if (eql(name, "@stat"))
                .call_stat
            else if (eql(name, "@getpid"))
                .call_getpid
            else if (eql(name, "@getppid"))
                .call_getppid
            else if (eql(name, "@getuid"))
                .call_getuid
            else if (eql(name, "@tcp_socket"))
                .call_tcp_socket
            else if (eql(name, "@tcp_listen"))
                .call_tcp_listen
            else if (eql(name, "@tcp_accept"))
                .call_tcp_accept
            else if (eql(name, "@tcp_connect"))
                .call_tcp_connect
            else if (eql(name, "@sock_send"))
                .call_sock_send
            else if (eql(name, "@sock_recv"))
                .call_sock_recv
            else if (eql(name, "@thread_join"))
                .call_thread_join
            else if (eql(name, "@mutex_create") or eql(name, "@mutex_init"))
                .call_mutex_create
            else if (eql(name, "@mutex_lock"))
                .call_mutex_lock
            else if (eql(name, "@mutex_unlock"))
                .call_mutex_unlock
            else if (eql(name, "@argc"))
                .call_argc
            else if (eql(name, "@argv"))
                .call_argv
            else if (eql(name, "@time_ns"))
                .call_time_ns
            else if (eql(name, "@work_item_id"))
                .call_work_item_id
            else if (eql(name, "@local_id"))
                .call_local_id
            else if (eql(name, "@group_id"))
                .call_group_id
            else if (eql(name, "@barrier"))
                .call_barrier
            else
                null;

            // Target capability gate: the wasm32-wasi runtime provides no OS
            // threads or blocking channel primitives. Fail closed with an
            // explicit diagnostic instead of emitting a program that traps.
            if (self.target.os == .wasi and builtin_op != null) {
                const needs_os_threads = switch (builtin_op.?) {
                    .call_thread_create, .call_thread_join, .call_chan_new, .call_chan_send, .call_chan_recv, .call_chan_close => true,
                    else => false,
                };
                if (needs_os_threads) {
                    self.recordErrorAt(error.Unsupported, name_node.source_id, name_node.line, name_node.col, "'{s}' is not available for target wasm32-wasi (no OS threads or blocking channels); use --target=x86_64-linux, the C11 backend for another host thread target, or --backend=vm", .{name});
                    const zero = self.allocVreg();
                    self.emit(.{ .op = .const_int, .dest = zero, .imm = 0 });
                    return 0;
                }
            }

            if (builtin_op) |bop| {
                if (bop == .call_assert_eq and ac >= 2) {
                    if (self.sema_info) |si| {
                        const t0 = si.node_types[arg_nodes[0]];
                        const t1 = si.node_types[arg_nodes[1]];
                        if (t0 == .string or t1 == .string) {
                            const eq_v = self.allocVreg();
                            self.emit(.{ .op = .call_string_eq, .dest = eq_v, .args = args, .arg_count = 2 });
                            var aargs: [8]u16 = @splat(0);
                            aargs[0] = eq_v;
                            const dest = self.allocVreg();
                            self.emit(.{ .op = .call_assert, .dest = dest, .args = aargs, .arg_count = 1 });
                            return dest;
                        } else if (t0.isFloat() or t1.isFloat()) {
                            const eq_v = self.allocVreg();
                            self.emit(.{ .op = .fcmp_eq, .dest = eq_v, .src1 = args[0], .src2 = args[1] });
                            var aargs: [8]u16 = @splat(0);
                            aargs[0] = eq_v;
                            const dest = self.allocVreg();
                            self.emit(.{ .op = .call_assert, .dest = dest, .args = aargs, .arg_count = 1 });
                            return dest;
                        }
                    }
                }
                const dest = self.allocVreg();
                self.emit(.{ .op = bop, .dest = dest, .args = args, .arg_count = ac });
                return dest;
            }

            if (self.findFn(name, 0)) |callee_fi| {
                if (self.sema_info) |si| {
                    const fn_ast = si.direct_call_fns[idx];
                    if (fn_ast != 0) {
                        var ordered: [8]u16 = @splat(0);
                        var wrapper = node.child2;
                        var source_index: usize = 0;
                        while (wrapper != 0) : (source_index += 1) {
                            const target = si.call_arg_targets[wrapper];
                            if (target != 0) ordered[target - 1] = args[source_index];
                            wrapper = self.ast.nodes[wrapper].child1;
                        }
                        var param = self.ast.nodes[fn_ast].child0;
                        var pi: u8 = 0;
                        while (param != 0) : (pi += 1) {
                            if (ordered[pi] == 0) ordered[pi] = self.genExpr(self.ast.nodes[param].child2);
                            param = self.ast.nodes[param].child1;
                        }
                        args = ordered;
                        ac = pi;
                    }
                }
                const dest = self.allocVreg();
                self.emit(.{
                    .op = .call,
                    .dest = dest,
                    .fn_name_start = name_node.text_start,
                    .fn_name_len = @intCast(name_node.text_len),
                    .fn_source_id = @intCast(name_node.source_id),
                    .callee_fn_idx = @intCast(callee_fi),
                    .args = args,
                    .arg_count = ac,
                });
                return dest;
            }

            self.recordErrorAt(error.UndefinedFunctionCall, name_node.source_id, name_node.line, name_node.col, "call to undefined function '{s}'", .{name});
            return 0;
        }

        // Indirect call via closure/fn pointer (local var or complex callee expression)
        if (ac > 7) {
            self.recordErrorAt(error.TooManyArgs, node.source_id, node.line, node.col, "indirect call exceeds 7 arguments", .{});
            return 0;
        }
        const fn_ptr = self.genExpr(node.child0);
        return self.emitClosureCall(fn_ptr, args[0..ac]);
    }
};
