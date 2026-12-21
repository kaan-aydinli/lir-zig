// ════════════════════════════════════════════════════════════════════════════
// PORTABLE IR VIRTUAL MACHINE — Executes verified IRModule on any host OS/CPU
// Provides exact LIR semantics (checked memory, zero-on-free, div/shift traps,
// IEEE-754 floats, closures, dynamic arrays, HashDoS-safe maps, threads/chans)
// with zero external toolchain or OS-specific machine-code dependencies.
// ════════════════════════════════════════════════════════════════════════════

const std = @import("std");
const builtin = @import("builtin");
const ir = @import("ir.zig");
const util = @import("../util.zig");

/// Io.File has no public seek wrapper in Zig 0.17; the vtable entry is the
/// only exposed route, so the VM's guest lseek goes through it.
fn fileSeekTo(f: std.Io.File, off: u64) std.Io.File.SeekError!void {
    const io = util.io();
    return io.vtable.fileSeekTo(io.userdata, f, off);
}

fn fileSeekBy(f: std.Io.File, off: i64) std.Io.File.SeekError!void {
    const io = util.io();
    return io.vtable.fileSeekBy(io.userdata, f, off);
}

const IRModule = ir.IRModule;
const IRFn = ir.IRFn;
const IRInst = ir.IRInst;
const IROp = ir.IROp;

const RODATA_BASE: u64 = 0x1000_0000;
const STACK_BASE: u64 = 0x2000_0000;
const HEAP_BASE: u64 = 0x4000_0000;
const STACK_BYTES: usize = 2 * 1024 * 1024;
const STACK_SLOT_COUNT: usize = @intCast((HEAP_BASE - STACK_BASE) / @as(u64, STACK_BYTES));
const ARRAY_TAG: u64 = 0x8000_0000;
const MAP_TAG: u64 = 0x9000_0000;
const CHAN_TAG: u64 = 0xA000_0000;
const MUTEX_TAG: u64 = 0xB000_0000;
const FN_TAG: u64 = 0xC000_0000;

const MAX_CALL_DEPTH: u32 = 2048;

/// Deterministic instruction budget for one VM run. Non-zero by design: a VM
/// without a step limit runs `while true {}` forever (host DoS), and the old
/// `max_steps = 0` default silently meant "no limit" because the (missing)
/// check compared against zero. Callers may lower it; raising it to 0 is
/// normalized back to the default in `run()` so the limit can never be
/// disabled by accident.
pub const DEFAULT_MAX_STEPS: u64 = 1_000_000_000;

/// Wall-clock budget for one VM run. The step limit catches tight guest
/// loops; this catches a run that stalls in blocking syscalls or guest
/// thread waits without executing instructions. Checked every 4096 steps
/// so the clock read is amortized to noise. 0 is normalized to the default
/// in `run()` — the budget cannot be disabled.
pub const DEFAULT_MAX_WALL_MS: u64 = 300_000;

/// Per-run VM budgets. Both defaults are non-zero; passing 0 for either is
/// normalized back to the default inside `run()` (a zero budget must never
/// silently mean "unlimited").
pub const ExecOptions = struct {
    max_steps: u64 = DEFAULT_MAX_STEPS,
    max_wall_ms: u64 = DEFAULT_MAX_WALL_MS,
};

pub const VMError = error{
    MissingMain,
    InvalidFunction,
    Trap,
    StackOverflow,
    MemoryFault,
    OutOfMemory,
    StepLimitExceeded,
    WallTimeExceeded,
    Exit,
};

pub const VMResult = struct {
    /// Why a run was cut short, so callers (CLI, REPL, differential tests)
    /// can name the failure instead of showing a bare exit code.
    pub const TrapKind = enum {
        none,
        trap,
        memory_fault,
        stack_overflow,
        step_limit,
        wall_time,
        other,
    };

    exit_code: i64 = 0,
    /// Instructions actually executed. The only cost number this compiler
    /// reports, because it is the only one it can measure.
    steps: u64 = 0,
    stdout: []u8 = &[_]u8{},
    stderr: []u8 = &[_]u8{},
    trapped: bool = false,
    trap_kind: TrapKind = .none,

    pub fn deinit(self: *VMResult, alloc: std.mem.Allocator) void {
        if (self.stdout.len > 0) alloc.free(self.stdout);
        if (self.stderr.len > 0) alloc.free(self.stderr);
        self.stdout = &[_]u8{};
        self.stderr = &[_]u8{};
    }
};

const HeapAlloc = struct {
    addr: u64,
    data: []u8,
    // Physical user capacity is independent of the 8-byte language header:
    // strings overwrite that header with their logical byte length.
    payload_size: usize,
    freed: bool = false,
};

const MapEntry = struct {
    key_int: u64 = 0,
    key_str: []u8 = &[_]u8{},
    val: u64 = 0,
    occupied: bool = false,
};

const VMArr = struct {
    items: std.ArrayListUnmanaged(u64) = .empty,
    freed: bool = false,
};

const VMMap = struct {
    str_keys: bool = false,
    entries: std.ArrayListUnmanaged(MapEntry) = .empty,
    count: usize = 0,
    freed: bool = false,
};

const VMChan = struct {
    mutex: std.Io.Mutex = .init,
    not_empty: std.Io.Condition = .init,
    not_full: std.Io.Condition = .init,
    buf: std.ArrayListUnmanaged(u64) = .empty,
    cap: usize = 1,
    closed: bool = false,
};

const VMStack = struct {
    base_addr: u64 = STACK_BASE,
    data: []u8 = &[_]u8{},
    top: usize = 0,
    active: bool = true,
};

const VMThread = struct {
    thread: std.Thread,
    exit_val: i64 = 0,
    joined: bool = false,
    join_mutex: std.Io.Mutex = .init,
    stack: VMStack = .{ .base_addr = 0, .active = false },
};

const OpenFile = struct {
    file: std.Io.File,
    open: bool = true,
};

fn stackSlice(stack: *VMStack, ptr: u64, size: usize) ?[]u8 {
    if (!stack.active or ptr < stack.base_addr) return null;
    const off_u64 = ptr - stack.base_addr;
    if (off_u64 > @as(u64, @intCast(stack.top))) return null;
    const off: usize = @intCast(off_u64);
    if (size > stack.top - off or stack.top > stack.data.len) return null;
    return stack.data[off..][0..size];
}

pub const VMState = struct {
    alloc: std.mem.Allocator,
    module: *const IRModule,
    source: []const u8,

    // Read-only interned strings buffer ([len:u64][bytes][NUL])
    rodata: std.ArrayListUnmanaged(u8) = .empty,
    str_vaddrs: [512]u64 = @splat(0),

    // Each guest thread owns a disjoint 2 MiB virtual stack slot. `stack_mem`
    // backs the main thread; spawned stacks are owned by their VMThread.
    stack_mem: std.ArrayListUnmanaged(u8) = .empty,
    main_stack: VMStack = .{},
    next_stack_slot: usize = 1,

    // Heap allocations
    mem_lock: std.Io.Mutex = .init,
    heap_allocs: std.ArrayListUnmanaged(HeapAlloc) = .empty,
    next_heap_addr: u64 = HEAP_BASE,

    // Arrays, maps, channels, mutexes, threads
    arrays: std.ArrayListUnmanaged(VMArr) = .empty,
    maps: std.ArrayListUnmanaged(VMMap) = .empty,
    chans: std.ArrayListUnmanaged(*VMChan) = .empty,
    mutexes: std.ArrayListUnmanaged(*std.Io.Mutex) = .empty,
    threads: std.ArrayListUnmanaged(*VMThread) = .empty,

    // Virtual file descriptors (0,1,2 reserved for stdio)
    files: std.ArrayListUnmanaged(?std.Io.File) = .empty,
    /// Current offset of each guest fd (index-aligned with `files`).
    /// Io.File has no getPos() in Zig 0.17, so the VM tracks the offset it
    /// itself moves through read/write/seek; pread/pwrite leave it alone.
    file_pos: std.ArrayListUnmanaged(u64) = .empty,

    // Instructions executed so far (deterministic: no wall-clock involved)
    steps: u64 = 0,

    // Instruction budget; see DEFAULT_MAX_STEPS. Never 0 while running.
    max_steps: u64 = DEFAULT_MAX_STEPS,

    // Wall-clock budget; see DEFAULT_MAX_WALL_MS. Never 0 while running.
    max_wall_ms: u64 = DEFAULT_MAX_WALL_MS,

    // Per-process CSPRNG key for heap redzone canaries. The cookie alone is a
    // public compile-time constant, so keying it keeps the stored canary
    // unpredictable to anything that can guess COOKIE. Not observable through
    // the guest ISA (canary bytes live past the allocation's checked extent),
    // so differential-test determinism of visible behaviour is preserved.
    heap_canary_key: u64 = 0,

    // Program arguments
    prog_args: []const []const u8 = &[_][]const u8{},

    // Optional stdio capture (for differential tests)
    capture_io: bool = false,
    has_exited: bool = false,
    exit_code: i64 = 0,
    io_lock: std.Io.Mutex = .init,
    out_buf: std.ArrayListUnmanaged(u8) = .empty,
    err_buf: std.ArrayListUnmanaged(u8) = .empty,

    // Monotonic timer start
    start_ns: i128 = 0,
    fn_addr_taken: [ir.MAX_FNS]bool = @splat(false),

    pub fn init(alloc: std.mem.Allocator, module: *const IRModule, source: []const u8) !*VMState {
        const self = try alloc.create(VMState);
        self.* = .{
            .alloc = alloc,
            .module = module,
            .source = source,
            .start_ns = (std.Io.Clock.now(.awake, util.io()).nanoseconds),
            .heap_canary_key = util.randomU64(),
        };
        errdefer self.deinit();
        if (@as(usize, module.fn_count) > module.fns.len or
            @as(usize, module.string_count) > module.string_offsets.len or
            @as(usize, module.string_count) > module.string_lens.len or
            @as(usize, module.string_count) > self.str_vaddrs.len or
            @as(usize, module.string_len) > module.strings.len or
            @as(usize, module.source_count) > module.sources.len or
            @as(usize, module.synth_len) > module.synth_buf.len)
        {
            return error.InvalidFunction;
        }
        for (module.fns[0..module.fn_count]) |*mf| {
            // Body-less extern declarations have zero blocks by design;
            // calling one traps in the .call arm before any block runs.
            if ((mf.block_count == 0 and !mf.accel.is_extern) or mf.block_count > mf.blocks.len or
                mf.param_count > mf.param_slots.len or mf.vreg_count == 0)
            {
                return error.InvalidFunction;
            }
            const function_src = module.sourceFor(mf.source_id, source);
            const function_name_start: usize = mf.name_start;
            const function_name_len: usize = mf.name_len;
            if (function_name_start > function_src.len or function_name_len > function_src.len - function_name_start) return error.InvalidFunction;
            for (mf.param_slots[0..mf.param_count]) |slot| {
                if (slot == 0 or slot > mf.total_locals) return error.InvalidFunction;
            }
            for (mf.blocks[0..mf.block_count]) |*mb| {
                if (mb.inst_count > mb.insts.len) return error.InvalidFunction;
                for (mb.insts[0..mb.inst_count]) |mi| {
                    if (mi.arg_count > mi.args.len) return error.InvalidFunction;
                    if ((mi.dest != 0 and mi.dest >= mf.vreg_count) or
                        (mi.src1 != 0 and mi.src1 >= mf.vreg_count) or
                        (mi.src2 != 0 and mi.src2 >= mf.vreg_count))
                    {
                        return error.InvalidFunction;
                    }
                    for (mi.args[0..mi.arg_count]) |arg| {
                        if (arg != 0 and arg >= mf.vreg_count) return error.InvalidFunction;
                    }
                    switch (mi.op) {
                        .load_local, .store_local, .addr_of => {
                            if (mi.slot == 0 or mi.slot > mf.total_locals) return error.InvalidFunction;
                        },
                        .alloca => {
                            if (mi.slot == 0 or mi.slot > mf.total_locals or mi.imm <= 0) return error.InvalidFunction;
                        },
                        .const_str => if (mi.str_idx >= module.string_count) return error.InvalidFunction,
                        .jump => if (mi.target_block >= mf.block_count) return error.InvalidFunction,
                        .cond_jump => if (mi.target_block >= mf.block_count or mi.alt_block >= mf.block_count) return error.InvalidFunction,
                        .phi => {
                            for (mi.phi_blocks[0..mi.arg_count]) |pred| {
                                if (pred >= mf.block_count) return error.InvalidFunction;
                            }
                        },
                        .fmadd => if (mi.imm < 0 or mi.imm >= mf.vreg_count) return error.InvalidFunction,
                        .fn_addr => if (mi.callee_fn_idx < 0 or @as(u32, @intCast(mi.callee_fn_idx)) >= module.fn_count) return error.InvalidFunction,
                        .call => {
                            if (mi.callee_fn_idx >= 0) {
                                if (@as(u32, @intCast(mi.callee_fn_idx)) >= module.fn_count) return error.InvalidFunction;
                            } else {
                                const callee_src = module.sourceFor(mi.fn_source_id, source);
                                const name_start: usize = mi.fn_name_start;
                                const name_len: usize = mi.fn_name_len;
                                if (name_start > callee_src.len or name_len > callee_src.len - name_start) return error.InvalidFunction;
                            }
                        },
                        .call_thread_create => {
                            const callee_src = module.sourceFor(mi.fn_source_id, source);
                            const name_start: usize = mi.fn_name_start;
                            const name_len: usize = mi.fn_name_len;
                            if (mi.arg_count < 2 or name_start > callee_src.len or name_len > callee_src.len - name_start) return error.InvalidFunction;
                        },
                        else => {},
                    }
                    if (mi.op == .fn_addr) {
                        self.fn_addr_taken[@intCast(mi.callee_fn_idx)] = true;
                    }
                }
            }
        }

        // Populate rodata matching LIR ABI: 8-byte len before string pointer, NUL after
        var si: u32 = 0;
        while (si < module.string_count) : (si += 1) {
            const off: usize = module.string_offsets[si];
            const len: usize = module.string_lens[si];
            const table_len: usize = module.string_len;
            if (off > table_len or len >= table_len - off or module.strings[off + len] != 0) {
                return error.InvalidFunction;
            }
            const bytes = module.strings[off..][0..len];
            // Align each string header to 8 bytes
            while ((self.rodata.items.len & 7) != 0) {
                try self.rodata.append(alloc, 0);
            }
            var len_le: [8]u8 = undefined;
            std.mem.writeInt(u64, &len_le, len, .little);
            try self.rodata.appendSlice(alloc, &len_le);
            const ptr_off = self.rodata.items.len;
            try self.rodata.appendSlice(alloc, bytes);
            try self.rodata.append(alloc, 0);
            self.str_vaddrs[si] = RODATA_BASE + ptr_off;
        }
        try self.stack_mem.resize(alloc, STACK_BYTES);
        @memset(self.stack_mem.items, 0);
        self.main_stack = .{ .base_addr = STACK_BASE, .data = self.stack_mem.items };
        // Reserve 0..2 as stdin/stdout/stderr placeholders
        try self.files.append(alloc, null);
        try self.files.append(alloc, null);
        try self.files.append(alloc, null);
        try self.file_pos.append(alloc, 0);
        try self.file_pos.append(alloc, 0);
        try self.file_pos.append(alloc, 0);
        return self;
    }

    pub fn deinit(self: *VMState) void {
        // A running guest thread may spawn another thread while the main
        // function is returning. Join by index until the append-only list is
        // stable, before freeing any VM state those threads can still touch.
        var thread_idx: usize = 0;
        while (true) {
            self.mem_lock.lockUncancelable(util.io());
            if (thread_idx >= self.threads.items.len) {
                self.mem_lock.unlock(util.io());
                break;
            }
            const th = self.threads.items[thread_idx];
            self.mem_lock.unlock(util.io());
            th.join_mutex.lockUncancelable(util.io());
            if (!th.joined) {
                th.thread.join();
                th.joined = true;
            }
            th.join_mutex.unlock(util.io());
            thread_idx += 1;
        }
        for (self.threads.items) |th| {
            if (th.stack.data.len > 0) self.alloc.free(th.stack.data);
            self.alloc.destroy(th);
        }
        self.threads.deinit(self.alloc);
        for (self.files.items) |mf| {
            if (mf) |f| f.close(util.io());
        }
        self.files.deinit(self.alloc);
        self.file_pos.deinit(self.alloc);
        for (self.heap_allocs.items) |*ha| {
            if (!ha.freed) @memset(ha.data, 0);
            self.alloc.free(ha.data);
        }
        self.heap_allocs.deinit(self.alloc);
        for (self.arrays.items) |*a| a.items.deinit(self.alloc);
        self.arrays.deinit(self.alloc);
        for (self.maps.items) |*m| {
            for (m.entries.items) |e| {
                if (e.occupied and e.key_str.len > 0) self.alloc.free(e.key_str);
            }
            m.entries.deinit(self.alloc);
        }
        self.maps.deinit(self.alloc);
        for (self.chans.items) |c| {
            c.buf.deinit(self.alloc);
            self.alloc.destroy(c);
        }
        self.chans.deinit(self.alloc);
        for (self.mutexes.items) |mx| self.alloc.destroy(mx);
        self.mutexes.deinit(self.alloc);
        self.rodata.deinit(self.alloc);
        self.stack_mem.deinit(self.alloc);
        self.out_buf.deinit(self.alloc);
        self.err_buf.deinit(self.alloc);
        self.alloc.destroy(self);
    }

    fn writeOut(self: *VMState, s: []const u8) void {
        if (self.capture_io) {
            self.io_lock.lockUncancelable(util.io());
            defer self.io_lock.unlock(util.io());
            self.out_buf.appendSlice(self.alloc, s) catch {};
        } else {
            util.printStr(s);
        }
    }

    fn writeErr(self: *VMState, s: []const u8) void {
        if (self.capture_io) {
            self.io_lock.lockUncancelable(util.io());
            defer self.io_lock.unlock(util.io());
            self.err_buf.appendSlice(self.alloc, s) catch {};
        } else {
            util.printErr(s);
        }
    }

    fn fnName(self: *const VMState, fi: u32) []const u8 {
        const f = &self.module.fns[fi];
        const fsrc = self.module.sourceFor(f.source_id, self.source);
        if (@as(usize, f.name_start) + @as(usize, f.name_len) <= fsrc.len) {
            return fsrc[f.name_start..][0..f.name_len];
        }
        return "";
    }

    fn findFn(self: *const VMState, name: []const u8) ?u32 {
        var i: u32 = 0;
        while (i < self.module.fn_count) : (i += 1) {
            if (util.eql(self.fnName(i), name)) return i;
        }
        return null;
    }

    /// Public domain tag; the actual secrecy comes from `heap_canary_key`
    /// (CSPRNG, per VMState). Canary word = heap_canary_key ^ COOKIE ^ size.
    pub const CANARY_COOKIE: u64 = 0xA55A5AA5C33C3CC3;

    pub fn allocHeap(self: *VMState, req_size: i64) VMError!u64 {
        if (req_size <= 0 or req_size > 256 * 1024 * 1024) return error.Trap;
        const sz: usize = @intCast(req_size);
        const total = std.math.add(usize, sz, 16) catch return error.Trap;
        const sz_u64: u64 = @intCast(sz);
        const total_u64: u64 = @intCast(total);
        const stride_unaligned = std.math.add(u64, total_u64, 64) catch return error.OutOfMemory;
        const stride_with_rounding = std.math.add(u64, stride_unaligned, 15) catch return error.OutOfMemory;
        const stride = stride_with_rounding & ~@as(u64, 15);
        const buf = self.alloc.alloc(u8, total) catch return error.OutOfMemory;
        errdefer self.alloc.free(buf);
        @memset(buf, 0);
        std.mem.writeInt(u64, buf[0..8], sz_u64, .little);
        std.mem.writeInt(u64, buf[8 + sz .. 16 + sz][0..8], self.heap_canary_key ^ CANARY_COOKIE ^ sz_u64, .little);
        self.mem_lock.lockUncancelable(util.io());
        defer self.mem_lock.unlock(util.io());
        const alloc_end = std.math.add(u64, self.next_heap_addr, total_u64) catch return error.OutOfMemory;
        const next_addr = std.math.add(u64, self.next_heap_addr, stride) catch return error.OutOfMemory;
        const payload_addr = std.math.add(u64, self.next_heap_addr, 8) catch return error.OutOfMemory;
        if (alloc_end >= ARRAY_TAG or next_addr > ARRAY_TAG) return error.OutOfMemory;
        const vaddr = self.next_heap_addr;
        self.heap_allocs.append(self.alloc, .{ .addr = vaddr, .data = buf, .payload_size = sz }) catch return error.OutOfMemory;
        // Commit the address only after the allocation record is appended.
        self.next_heap_addr = next_addr;
        return payload_addr;
    }

    fn findHeapAllocIdx(items: []const HeapAlloc, ptr: u64) ?usize {
        if (items.len == 0 or ptr < items[0].addr) return null;
        var lo: usize = 0;
        var hi: usize = items.len;
        while (lo + 1 < hi) {
            const mid = lo + (hi - lo) / 2;
            if (items[mid].addr <= ptr) {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        return lo;
    }

    pub fn freeHeap(self: *VMState, ptr: u64) VMError!void {
        if (ptr == 0) return;
        if (ptr < HEAP_BASE or ptr >= 0x8000_0000_0000) return error.MemoryFault;
        self.mem_lock.lockUncancelable(util.io());
        defer self.mem_lock.unlock(util.io());
        if (findHeapAllocIdx(self.heap_allocs.items, ptr)) |idx| {
            const ha = &self.heap_allocs.items[idx];
            if (ptr == ha.addr + 8) {
                if (ha.freed) return error.MemoryFault; // double free
                const sz = ha.payload_size;
                const expected_len = std.math.add(usize, sz, 16) catch return error.MemoryFault;
                if (ha.data.len != expected_len) return error.MemoryFault;
                const canary_start = std.math.add(usize, 8, sz) catch return error.MemoryFault;
                const got_canary = std.mem.readInt(u64, ha.data[canary_start..][0..8], .little);
                if (got_canary != (self.heap_canary_key ^ CANARY_COOKIE ^ @as(u64, @intCast(sz)))) return error.MemoryFault;
                @memset(ha.data, 0); // zero-wipe on free
                ha.freed = true;
                return;
            }
        }
        return error.MemoryFault;
    }

    pub fn resolveSlice(self: *VMState, ptr: u64, size: usize, write_access: bool) VMError![]u8 {
        if (ptr < 4096 or ptr >= 0x8000_0000_0000) return error.MemoryFault;
        _ = std.math.add(u64, ptr, @as(u64, size)) catch return error.MemoryFault;
        if (ptr >= RODATA_BASE and ptr < STACK_BASE) {
            if (write_access) return error.MemoryFault; // W^X: rodata is read-only
            // Allow reading header at ptr-8 (within rodata)
            const off: usize = @intCast(ptr - RODATA_BASE);
            if (off > self.rodata.items.len or size > self.rodata.items.len - off) return error.MemoryFault;
            return self.rodata.items[off..][0..size];
        }
        if (ptr >= STACK_BASE and ptr < HEAP_BASE) {
            self.mem_lock.lockUncancelable(util.io());
            defer self.mem_lock.unlock(util.io());
            if (stackSlice(&self.main_stack, ptr, size)) |slice| return slice;
            for (self.threads.items) |th| {
                if (stackSlice(&th.stack, ptr, size)) |slice| return slice;
            }
            return error.MemoryFault;
        }
        if (ptr >= HEAP_BASE and ptr < ARRAY_TAG) {
            self.mem_lock.lockUncancelable(util.io());
            defer self.mem_lock.unlock(util.io());
            if (findHeapAllocIdx(self.heap_allocs.items, ptr)) |idx| {
                const ha = self.heap_allocs.items[idx];
                const visible_len = std.math.add(usize, 8, ha.payload_size) catch return error.MemoryFault;
                const visible_len_u64: u64 = @intCast(visible_len);
                const payload_end = std.math.add(u64, ha.addr, visible_len_u64) catch return error.MemoryFault;
                if (ptr >= ha.addr and ptr < payload_end) {
                    if (ha.freed) return error.MemoryFault; // UAF trap
                    if (write_access and ptr < ha.addr + 8) return error.MemoryFault; // Prevent heap metadata tampering
                    const off: usize = @intCast(ptr - ha.addr);
                    if (off > visible_len or size > visible_len - off) return error.MemoryFault; // Exclude canary and red zone
                    if (ha.data.len < visible_len) return error.MemoryFault;
                    return ha.data[off..][0..size];
                }
            }
        }
        return error.MemoryFault;
    }

    fn readU8(self: *VMState, ptr: u64) VMError!u8 {
        const s = try self.resolveSlice(ptr, 1, false);
        return s[0];
    }
    fn writeU8(self: *VMState, ptr: u64, val: u8) VMError!void {
        const s = try self.resolveSlice(ptr, 1, true);
        s[0] = val;
    }
    fn readU32(self: *VMState, ptr: u64) VMError!u32 {
        const s = try self.resolveSlice(ptr, 4, false);
        return std.mem.readInt(u32, s[0..4], .little);
    }
    fn writeU32(self: *VMState, ptr: u64, val: u32) VMError!void {
        const s = try self.resolveSlice(ptr, 4, true);
        std.mem.writeInt(u32, s[0..4], val, .little);
    }
    /// Container for the f64 view of a byte buffer: an f64 is stored as its
    /// IEEE-754 bits, which is what readU64/writeU64 already move.
    inline fn loadF64(self: *VMState, base: u64, index: usize) VMError!f64 {
        return @bitCast(try self.readU64(base + index * 8));
    }

    inline fn storeF64(self: *VMState, base: u64, index: usize, v: f64) VMError!void {
        try self.writeU64(base + index * 8, @bitCast(v));
    }

    /// @vnni_dot_u8_i8 reference: exact i32 sum of (u8)x[i] * (i8)w[i] over
    /// [0, n), returned sign-extended in a u64 vreg. Accumulation wraps in
    /// i32 exactly like the hardware `vpdpbusd` accumulator, so the VM, the
    /// AVX-512_VNNI blob and the scalar blob agree bit for bit. n < 0 traps;
    /// out-of-range buffers fault through the checked byte readers.
    fn vnniDotU8I8(self: *VMState, x: u64, w: u64, n_in: i64) VMError!u64 {
        if (n_in < 0) return error.Trap;
        const n: usize = @intCast(n_in);
        var acc: i32 = 0;
        var i: usize = 0;
        while (i < n) : (i += 1) {
            const xv: u8 = try self.readU8(x + @as(u64, @intCast(i)));
            const wv: i8 = @bitCast(try self.readU8(w + @as(u64, @intCast(i))));
            acc +%= @as(i32, xv) *% @as(i32, wv);
        }
        return @bitCast(@as(i64, acc));
    }

    /// @gemm_f64 reference: C[m,n] = beta*C + op(A)@op(B).
    ///
    /// Mirrors the native kernel's validation exactly: unknown flag bits,
    /// negative dimensions, an overflowing byte span and an aliased C all
    /// trap; m or n zero returns 0 without touching memory; k zero reduces to
    /// the beta scaling of C.
    fn gemmF64(
        self: *VMState,
        a: u64,
        b: u64,
        c: u64,
        m_in: i64,
        k_in: i64,
        n_in: i64,
        flags: u64,
    ) VMError!u64 {
        if ((flags & ~@as(u64, 7)) != 0) return error.Trap;
        if (m_in < 0 or k_in < 0 or n_in < 0) return error.Trap;
        const m: usize = @intCast(m_in);
        const k: usize = @intCast(k_in);
        const n: usize = @intCast(n_in);
        const trans_a = (flags & 2) != 0;
        const trans_b = (flags & 4) != 0;
        const accum = (flags & 1) != 0;

        const a_elems = if (trans_a) std.math.mul(usize, k, m) catch return error.Trap else std.math.mul(usize, m, k) catch return error.Trap;
        const b_elems = if (trans_b) std.math.mul(usize, n, k) catch return error.Trap else std.math.mul(usize, k, n) catch return error.Trap;
        const c_elems = std.math.mul(usize, m, n) catch return error.Trap;
        const a_bytes = std.math.mul(usize, a_elems, 8) catch return error.Trap;
        const b_bytes = std.math.mul(usize, b_elems, 8) catch return error.Trap;
        const c_bytes = std.math.mul(usize, c_elems, 8) catch return error.Trap;

        if (c_bytes != 0) {
            if (a_bytes != 0 and rangesOverlap(c, c_bytes, a, a_bytes)) return error.Trap;
            if (b_bytes != 0 and rangesOverlap(c, c_bytes, b, b_bytes)) return error.Trap;
        }
        if (m == 0 or n == 0) return 0;
        if (k == 0) {
            if (!accum) {
                var e: usize = 0;
                while (e < c_elems) : (e += 1) try self.storeF64(c, e, 0.0);
            }
            return 0;
        }
        var r: usize = 0;
        while (r < m) : (r += 1) {
            var j: usize = 0;
            while (j < n) : (j += 1) {
                var acc: f64 = 0.0;
                var p: usize = 0;
                while (p < k) : (p += 1) {
                    const av = if (trans_a) try self.loadF64(a, p * m + r) else try self.loadF64(a, r * k + p);
                    const bv = if (trans_b) try self.loadF64(b, j * k + p) else try self.loadF64(b, p * n + j);
                    acc += av * bv;
                }
                const idx = r * n + j;
                const out = if (accum) acc + try self.loadF64(c, idx) else acc;
                try self.storeF64(c, idx, out);
            }
        }
        return 0;
    }

    /// 2^k as f64, exact exponent-field construction; mirrors `mt_pow2_int`.
    fn vmPow2Int(k: i64) f64 {
        if (k >= 1024) return @bitCast(@as(u64, 0x7FEFFFFFFFFFFFFF));
        if (k < -1074) return 0.0;
        if (k == -1074) return @bitCast(@as(u64, 0x1));
        if (k <= -1022) {
            const sh: u6 = @intCast(k + 1074);
            return @bitCast(@as(u64, 1) << sh);
        }
        const e: u64 = @intCast(k + 1023);
        return @bitCast(e << 52);
    }

    /// exp(x): clamp +-700, k = floor(x/ln2), 14-term Taylor in y = x - k*ln2.
    /// Mirrors `mt4_exp` and the kernel blob's `expScalar`.
    fn vmExp(x: f64) f64 {
        var xc = x;
        if (xc > 700.0) xc = 700.0;
        if (xc < -700.0) xc = -700.0;
        const t = xc * @as(f64, @bitCast(@as(u64, 0x3FF71547652B82FE)));
        const lo = @floor(t);
        const frac = t - lo;
        const y = frac * @as(f64, @bitCast(@as(u64, 0x3FE62E42FEFA39EF)));
        var term: f64 = 1.0;
        var s: f64 = 1.0;
        var k: i64 = 1;
        while (k <= 14) : (k += 1) {
            term = term * y / @as(f64, @as(f64, @floatFromInt(k)));
            s = s + term;
        }
        return s * vmPow2Int(@intFromFloat(lo));
    }

    /// log2(x) for x > 0: exponent field + 3-term series in z = (m-1)/(m+1).
    /// Mirrors `mt_log2_f` and the kernel blob's `log2Scalar`.
    fn vmLog2(x: f64) f64 {
        if (x <= 0.0) return 0.0;
        const b: u64 = @bitCast(x);
        var e: i64 = @as(i64, @intCast((b >> 52) & 2047)) - 1023;
        var m = x * vmPow2Int(0 - e);
        if (m < 1.0) {
            m = m * 2.0;
            e = e - 1;
        }
        const z = (m - 1.0) / (m + 1.0);
        const z2 = z * z;
        const c3: f64 = @bitCast(@as(u64, 0x3FD5555555555555));
        const c5: f64 = @bitCast(@as(u64, 0x3FC999999999999A));
        const c7: f64 = @bitCast(@as(u64, 0x3FC2492492492492));
        const inv_ln2: f64 = @bitCast(@as(u64, 0x3FF71547652B82FE));
        const l = 2.0 * z * (1.0 + z2 * c3 + z2 * z2 * c5 + z2 * z2 * z2 * c7) * inv_ln2;
        return @as(f64, @floatFromInt(e)) + l;
    }

    /// @ce_head_f64 reference implementation: row-by-row scalar softmax
    /// cross-entropy over `n_pos` rows with optional backward gradients.
    /// Same validation, same traps, same aliasing rules and the same 14-term
    /// exp / 3-term log2 series as the native kernel blob, so the VM defines
    /// the semantics the other backends reproduce.
    fn ceHeadF64(
        self: *VMState,
        h2: u64,
        head: u64,
        targets: u64,
        dhead: u64,
        dh2: u64,
        n_pos_in: i64,
        meta: u64,
    ) VMError!u64 {
        if ((meta >> 49) != 0) return error.Trap;
        const v64: u64 = meta & 0xFFFFFF;
        const d64: u64 = (meta >> 24) & 0xFFFFFF;
        const backward = ((meta >> 48) & 1) != 0;
        if (v64 == 0 or d64 == 0 or v64 > 512) return error.Trap;
        if (n_pos_in < 0) return error.Trap;
        const n_pos: usize = @intCast(n_pos_in);
        const d: usize = @intCast(d64);
        const v: usize = @intCast(v64);

        const h2_elems = std.math.mul(usize, n_pos, d) catch return error.Trap;
        const head_elems = std.math.mul(usize, d, v) catch return error.Trap;
        if (h2_elems > (std.math.maxInt(usize) >> 3) or
            head_elems > (std.math.maxInt(usize) >> 3) or
            n_pos > (std.math.maxInt(usize) >> 3)) return error.Trap;
        const h2_bytes = h2_elems * 8;
        const head_bytes = head_elems * 8;
        const tgt_bytes = n_pos * 8;

        if (h2_bytes != 0 and h2 > std.math.maxInt(u64) - h2_bytes) return error.Trap;
        if (head_bytes != 0 and head > std.math.maxInt(u64) - head_bytes) return error.Trap;
        if (tgt_bytes != 0 and targets > std.math.maxInt(u64) - tgt_bytes) return error.Trap;

        if (backward) {
            if (head_bytes != 0 and dhead > std.math.maxInt(u64) - head_bytes) return error.Trap;
            if (h2_bytes != 0 and dh2 > std.math.maxInt(u64) - h2_bytes) return error.Trap;
            if (head_bytes != 0) {
                if (h2_bytes != 0 and rangesOverlap(dhead, head_bytes, h2, h2_bytes)) return error.Trap;
                if (rangesOverlap(dhead, head_bytes, head, head_bytes)) return error.Trap;
                if (tgt_bytes != 0 and rangesOverlap(dhead, head_bytes, targets, tgt_bytes)) return error.Trap;
                if (h2_bytes != 0 and rangesOverlap(dhead, head_bytes, dh2, h2_bytes)) return error.Trap;
            }
            if (h2_bytes != 0) {
                if (rangesOverlap(dh2, h2_bytes, h2, h2_bytes)) return error.Trap;
                if (head_bytes != 0 and rangesOverlap(dh2, h2_bytes, head, head_bytes)) return error.Trap;
                if (tgt_bytes != 0 and rangesOverlap(dh2, h2_bytes, targets, tgt_bytes)) return error.Trap;
            }
        }

        if (n_pos == 0) return @bitCast(@as(f64, 0.0));

        var logits: [512]f64 = undefined;
        var drow: [512]f64 = undefined;
        var total: f64 = 0.0;
        var t: usize = 0;
        while (t < n_pos) : (t += 1) {
            var j: usize = 0;
            while (j < v) : (j += 1) {
                var a: f64 = 0.0;
                var i: usize = 0;
                while (i < d) : (i += 1) {
                    a += try self.loadF64(h2, t * d + i) * try self.loadF64(head, i * v + j);
                }
                logits[j] = a;
            }
            var mx: f64 = -1000000000.0;
            j = 0;
            while (j < v) : (j += 1) {
                if (logits[j] > mx) mx = logits[j];
            }
            var den: f64 = 0.0;
            j = 0;
            while (j < v) : (j += 1) {
                const e = vmExp(logits[j] - mx);
                logits[j] = e;
                den += e;
            }
            if (den <= 0.0) den = 1.0;
            const sym = @as(i64, @bitCast(try self.readU64(targets + t * 8)));
            const in_range = sym >= 0 and @as(u64, @intCast(sym)) < v64;
            var p_sym: f64 = 0.0;
            if (in_range) p_sym = logits[@intCast(sym)] / den;
            if (p_sym > 0.0) total += 0.0 - vmLog2(p_sym);
            if (backward) {
                j = 0;
                while (j < v) : (j += 1) drow[j] = logits[j] / den;
                if (in_range) drow[@intCast(sym)] -= 1.0;
                var i: usize = 0;
                while (i < d) : (i += 1) {
                    const hv = try self.loadF64(h2, t * d + i);
                    var s: f64 = 0.0;
                    j = 0;
                    while (j < v) : (j += 1) {
                        const hv_j = try self.loadF64(head, i * v + j);
                        s += drow[j] * hv_j;
                        const cur = try self.loadF64(dhead, i * v + j);
                        try self.storeF64(dhead, i * v + j, cur + hv * drow[j]);
                    }
                    const cur2 = try self.loadF64(dh2, t * d + i);
                    try self.storeF64(dh2, t * d + i, cur2 + s);
                }
            }
        }
        return @bitCast(total);
    }

    /// sigmoid with the decoder's one-exp shape (mt4_sigmoid): |x| drives the
    /// exp, x >= 0 selects 1/(1+e), x < 0 selects e/(1+e).
    fn vmSigmoid(x: f64) f64 {
        var ax = x;
        if (x < 0.0) ax = 0.0 - x;
        const e = vmExp(0.0 - ax);
        const den = 1.0 + e;
        if (x >= 0.0) return 1.0 / den;
        return e / den;
    }

    fn vmSilu(x: f64) f64 {
        return x * vmSigmoid(x);
    }

    fn checkElemSpan(ptr: u64, elems: usize) VMError!void {
        if (elems > (std.math.maxInt(usize) >> 3)) return error.Trap;
        const bytes = elems * 8;
        if (bytes != 0 and ptr > std.math.maxInt(u64) - bytes) return error.Trap;
    }

    /// @swiglu_fwd_f64 reference: out[i] = silu(g[i]) * u[i].
    fn swigluFwdF64(self: *VMState, g: u64, u: u64, out: u64, n_in: i64) VMError!u64 {
        if (n_in < 0) return error.Trap;
        const n: usize = @intCast(n_in);
        try checkElemSpan(g, n);
        try checkElemSpan(u, n);
        try checkElemSpan(out, n);
        if (n != 0) {
            const bytes: u64 = @intCast(n * 8);
            if (rangesOverlap(out, bytes, g, bytes)) return error.Trap;
            if (rangesOverlap(out, bytes, u, bytes)) return error.Trap;
            var i: usize = 0;
            while (i < n) : (i += 1) {
                const gv = try self.loadF64(g, i);
                const uv = try self.loadF64(u, i);
                try self.storeF64(out, i, vmSilu(gv) * uv);
            }
        }
        return 0;
    }

    /// @swiglu_bwd_f64 reference: dg = da*u*dsilu(g), du = da*silu(g).
    fn swigluBwdF64(self: *VMState, da: u64, g: u64, u: u64, dg: u64, du: u64, n_in: i64) VMError!u64 {
        if (n_in < 0) return error.Trap;
        const n: usize = @intCast(n_in);
        try checkElemSpan(da, n);
        try checkElemSpan(g, n);
        try checkElemSpan(u, n);
        try checkElemSpan(dg, n);
        try checkElemSpan(du, n);
        if (n != 0) {
            const bytes: u64 = @intCast(n * 8);
            const ins = [_]u64{ da, g, u };
            const outs = [_]u64{ dg, du };
            for (outs, 0..) |o, oi| {
                for (ins) |inp| {
                    if (rangesOverlap(o, bytes, inp, bytes)) return error.Trap;
                }
                for (outs[oi + 1 ..]) |o2| {
                    if (rangesOverlap(o, bytes, o2, bytes)) return error.Trap;
                }
            }
            var i: usize = 0;
            while (i < n) : (i += 1) {
                const dd = try self.loadF64(da, i);
                const ag = try self.loadF64(g, i);
                const au = try self.loadF64(u, i);
                const sg = vmSigmoid(ag);
                try self.storeF64(dg, i, dd * au * (sg * (1.0 + ag * (1.0 - sg))));
                try self.storeF64(du, i, dd * (ag * sg));
            }
        }
        return 0;
    }

    const DwDims = struct { d: usize, win: usize };

    fn dwDims(d_in: i64, win_in: i64) VMError!DwDims {
        if (d_in <= 0 or win_in <= 0 or win_in > 64) return error.Trap;
        if (d_in > 0xFFFFFF or win_in > 0xFFFFFF) return error.Trap;
        return .{ .d = @intCast(d_in), .win = @intCast(win_in) };
    }

    /// @dwconv1d_fwd_f64 reference: causal depthwise conv, win taps per channel.
    fn dwconv1dFwdF64(self: *VMState, x: u64, w: u64, out: u64, t_in: i64, d_in: i64, win_in: i64) VMError!u64 {
        if (t_in < 0) return error.Trap;
        const dm = try dwDims(d_in, win_in);
        const t_len: usize = @intCast(t_in);
        const d = dm.d;
        const win = dm.win;
        const x_elems = std.math.mul(usize, t_len, d) catch return error.Trap;
        const w_elems = std.math.mul(usize, d, win) catch return error.Trap;
        try checkElemSpan(x, x_elems);
        try checkElemSpan(w, w_elems);
        try checkElemSpan(out, x_elems);
        if (x_elems != 0) {
            const bytes: u64 = @intCast(x_elems * 8);
            if (rangesOverlap(out, bytes, x, bytes)) return error.Trap;
            const wbytes: u64 = @intCast(w_elems * 8);
            if (rangesOverlap(out, bytes, w, wbytes)) return error.Trap;
        }
        var t: usize = 0;
        while (t < t_len) : (t += 1) {
            var c: usize = 0;
            while (c < d) : (c += 1) {
                var a: f64 = 0.0;
                var j: usize = 0;
                while (j < win) : (j += 1) {
                    const back = @as(i64, @intCast(t)) - @as(i64, @intCast(win)) + 1 + @as(i64, @intCast(j));
                    var v: f64 = 0.0;
                    if (back >= 0) v = try self.loadF64(x, @as(usize, @intCast(back)) * d + c);
                    a += v * try self.loadF64(w, c * win + j);
                }
                try self.storeF64(out, t * d + c, a);
            }
        }
        return 0;
    }

    /// @dwconv1d_bwd_f64 reference. dw accumulates (it is not cleared); dx
    /// accumulates too, matching the decoder's backward loop.
    fn dwconv1dBwdF64(self: *VMState, x: u64, w: u64, dout: u64, dx: u64, dw: u64, t_in: i64, packed_in: u64) VMError!u64 {
        if ((packed_in >> 48) != 0) return error.Trap;
        if (t_in < 0) return error.Trap;
        const dm = try dwDims(@intCast(packed_in & 0xFFFFFFFF), @intCast((packed_in >> 32) & 0xFFFF));
        const t_len: usize = @intCast(t_in);
        const d = dm.d;
        const win = dm.win;
        const x_elems = std.math.mul(usize, t_len, d) catch return error.Trap;
        const w_elems = std.math.mul(usize, d, win) catch return error.Trap;
        try checkElemSpan(x, x_elems);
        try checkElemSpan(w, w_elems);
        try checkElemSpan(dout, x_elems);
        try checkElemSpan(dx, x_elems);
        try checkElemSpan(dw, w_elems);
        if (x_elems != 0) {
            const xbytes: u64 = @intCast(x_elems * 8);
            const wbytes: u64 = @intCast(w_elems * 8);
            const ins = [_]u64{ x, w, dout };
            const ins_bytes = [_]u64{ xbytes, wbytes, xbytes };
            const outs = [_]u64{ dx, dw };
            const outs_bytes = [_]u64{ xbytes, wbytes };
            for (outs, 0..) |o, oi| {
                for (ins, 0..) |inp, ii| {
                    if (rangesOverlap(o, outs_bytes[oi], inp, ins_bytes[ii])) return error.Trap;
                }
                for (outs[oi + 1 ..], oi + 1..) |o2, oi2| {
                    if (rangesOverlap(o, outs_bytes[oi], o2, outs_bytes[oi2])) return error.Trap;
                }
            }
        }
        var t: usize = 0;
        while (t < t_len) : (t += 1) {
            var c: usize = 0;
            while (c < d) : (c += 1) {
                const gc = try self.loadF64(dout, t * d + c);
                var j: usize = 0;
                while (j < win) : (j += 1) {
                    const back = @as(i64, @intCast(t)) - @as(i64, @intCast(win)) + 1 + @as(i64, @intCast(j));
                    var v: f64 = 0.0;
                    if (back >= 0) v = try self.loadF64(x, @as(usize, @intCast(back)) * d + c);
                    try self.storeF64(dw, c * win + j, (try self.loadF64(dw, c * win + j)) + v * gc);
                    if (back >= 0) {
                        const bi: usize = @intCast(back);
                        const wv = try self.loadF64(w, c * win + j);
                        try self.storeF64(dx, bi * d + c, (try self.loadF64(dx, bi * d + c)) + wv * gc);
                    }
                }
            }
        }
        return 0;
    }

    const AttnDims = struct { d: usize, dqk: usize, win: usize };

    fn attnDims(dims: u64) VMError!AttnDims {
        if ((dims >> 48) != 0) return error.Trap;
        const d: usize = @intCast(dims & 0xFFFF);
        const dqk: usize = @intCast((dims >> 16) & 0xFFFF);
        const win: usize = @intCast((dims >> 32) & 0xFFFF);
        if (d == 0 or dqk == 0 or win == 0 or win > 64) return error.Trap;
        return .{ .d = d, .dqk = dqk, .win = win };
    }

    /// @win_attn_fwd_f64 reference: causal sliding-window single-head attention.
    fn winAttnFwdF64(self: *VMState, q: u64, k: u64, v: u64, out: u64, t_in: i64, dims: u64) VMError!u64 {
        const am = try attnDims(dims);
        if (t_in < 0) return error.Trap;
        const t_len: usize = @intCast(t_in);
        const d = am.d;
        const dqk = am.dqk;
        const win = am.win;
        const q_elems = std.math.mul(usize, t_len, dqk) catch return error.Trap;
        const v_elems = std.math.mul(usize, t_len, d) catch return error.Trap;
        try checkElemSpan(q, q_elems);
        try checkElemSpan(k, q_elems);
        try checkElemSpan(v, v_elems);
        try checkElemSpan(out, v_elems);
        if (v_elems != 0) {
            const vbytes: u64 = @intCast(v_elems * 8);
            const qbytes: u64 = @intCast(q_elems * 8);
            if (rangesOverlap(out, vbytes, q, qbytes)) return error.Trap;
            if (rangesOverlap(out, vbytes, k, qbytes)) return error.Trap;
            if (rangesOverlap(out, vbytes, v, vbytes)) return error.Trap;
        }
        var score: [64]f64 = undefined;
        var prob: [64]f64 = undefined;
        const scale = 1.0 / @sqrt(@as(f64, @floatFromInt(dqk)));
        var t: usize = 0;
        while (t < t_len) : (t += 1) {
            const from: usize = if (t + 1 > win) t + 1 - win else 0;
            const n = t - from + 1;
            var mx: f64 = -1000000000.0;
            var j: usize = from;
            var c: usize = 0;
            while (j <= t) : ({
                j += 1;
                c += 1;
            }) {
                var s: f64 = 0.0;
                var iq: usize = 0;
                while (iq < dqk) : (iq += 1) {
                    s += (try self.loadF64(q, t * dqk + iq)) * (try self.loadF64(k, j * dqk + iq));
                }
                s = s * scale;
                score[c] = s;
                if (s > mx) mx = s;
            }
            var den: f64 = 0.0;
            c = 0;
            while (c < n) : (c += 1) {
                const e = vmExp(score[c] - mx);
                prob[c] = e;
                den += e;
            }
            if (den <= 0.0) den = 1.0;
            var d3: usize = 0;
            while (d3 < d) : (d3 += 1) {
                var a: f64 = 0.0;
                c = 0;
                while (c < n) : (c += 1) {
                    a += (prob[c] / den) * (try self.loadF64(v, (from + c) * d + d3));
                }
                try self.storeF64(out, t * d + d3, a);
            }
        }
        return 0;
    }

    /// @win_attn_bwd_f64 reference. ptrs is a [7]i64 array in memory:
    /// q, k, v, datt, dq, dk, dv. dq/dk/dv accumulate (the decoder's gradients
    /// are zeroed before the backward pass, not by this kernel).
    fn winAttnBwdF64(self: *VMState, ptrs: u64, t_in: i64, dims: u64) VMError!u64 {
        const am = try attnDims(dims);
        if (t_in < 0) return error.Trap;
        const t_len: usize = @intCast(t_in);
        const d = am.d;
        const dqk = am.dqk;
        const win = am.win;
        const q_elems = std.math.mul(usize, t_len, dqk) catch return error.Trap;
        const v_elems = std.math.mul(usize, t_len, d) catch return error.Trap;
        try checkElemSpan(ptrs, 7);
        const q = try self.readU64(ptrs + 0);
        const k = try self.readU64(ptrs + 8);
        const v = try self.readU64(ptrs + 16);
        const datt = try self.readU64(ptrs + 24);
        const dq = try self.readU64(ptrs + 32);
        const dk = try self.readU64(ptrs + 40);
        const dv = try self.readU64(ptrs + 48);
        try checkElemSpan(q, q_elems);
        try checkElemSpan(k, q_elems);
        try checkElemSpan(v, v_elems);
        try checkElemSpan(datt, v_elems);
        try checkElemSpan(dq, q_elems);
        try checkElemSpan(dk, q_elems);
        try checkElemSpan(dv, v_elems);
        if (v_elems != 0) {
            const qbytes: u64 = @intCast(q_elems * 8);
            const vbytes: u64 = @intCast(v_elems * 8);
            const ins = [_]u64{ q, k, v, datt };
            const ins_bytes = [_]u64{ qbytes, qbytes, vbytes, vbytes };
            const outs = [_]u64{ dq, dk, dv };
            const outs_bytes = [_]u64{ qbytes, qbytes, vbytes };
            for (outs, 0..) |o, oi| {
                for (ins, 0..) |inp, ii| {
                    if (rangesOverlap(o, outs_bytes[oi], inp, ins_bytes[ii])) return error.Trap;
                }
                for (outs[oi + 1 ..], oi + 1..) |o2, oi2| {
                    if (rangesOverlap(o, outs_bytes[oi], o2, outs_bytes[oi2])) return error.Trap;
                }
            }
        }
        var score: [64]f64 = undefined;
        var prob: [64]f64 = undefined;
        var dp: [64]f64 = undefined;
        const scale = 1.0 / @sqrt(@as(f64, @floatFromInt(dqk)));
        var t: usize = 0;
        while (t < t_len) : (t += 1) {
            const from: usize = if (t + 1 > win) t + 1 - win else 0;
            const n = t - from + 1;
            var mx: f64 = -1000000000.0;
            var j: usize = from;
            var c: usize = 0;
            while (j <= t) : ({
                j += 1;
                c += 1;
            }) {
                var s: f64 = 0.0;
                var iq: usize = 0;
                while (iq < dqk) : (iq += 1) {
                    s += (try self.loadF64(q, t * dqk + iq)) * (try self.loadF64(k, j * dqk + iq));
                }
                s = s * scale;
                score[c] = s;
                if (s > mx) mx = s;
            }
            var den: f64 = 0.0;
            c = 0;
            while (c < n) : (c += 1) {
                const e = vmExp(score[c] - mx);
                prob[c] = e;
                den += e;
            }
            if (den <= 0.0) den = 1.0;
            // dv[j] += p_j * datt[t]
            c = 0;
            j = from;
            while (c < n) : ({
                c += 1;
                j += 1;
            }) {
                const pr = prob[c] / den;
                var d4: usize = 0;
                while (d4 < d) : (d4 += 1) {
                    const cur = try self.loadF64(dv, j * d + d4);
                    try self.storeF64(dv, j * d + d4, cur + pr * (try self.loadF64(datt, t * d + d4)));
                }
            }
            // dp[c] = datt[t] . v[j], wsum = sum_c (prob[c]/den) * dp[c]
            var wsum: f64 = 0.0;
            c = 0;
            while (c < n) : (c += 1) {
                var acc: f64 = 0.0;
                var d5: usize = 0;
                const jj = from + c;
                while (d5 < d) : (d5 += 1) {
                    acc += (try self.loadF64(datt, t * d + d5)) * (try self.loadF64(v, jj * d + d5));
                }
                dp[c] = acc;
                wsum += (prob[c] / den) * acc;
            }
            // ds = p * (dp - wsum); dq[t] += ds*scale*k[j]; dk[j] += ds*scale*q[t]
            c = 0;
            while (c < n) : (c += 1) {
                const ds = (prob[c] / den) * (dp[c] - wsum);
                const jj = from + c;
                var ik: usize = 0;
                while (ik < dqk) : (ik += 1) {
                    const kq = ds * scale;
                    const curq = try self.loadF64(dq, t * dqk + ik);
                    try self.storeF64(dq, t * dqk + ik, curq + kq * (try self.loadF64(k, jj * dqk + ik)));
                    const curk = try self.loadF64(dk, jj * dqk + ik);
                    try self.storeF64(dk, jj * dqk + ik, curk + kq * (try self.loadF64(q, t * dqk + ik)));
                }
            }
        }
        return 0;
    }

    fn rangesOverlap(x: u64, x_len: usize, y: u64, y_len: usize) bool {
        const x_hi = x +% @as(u64, @intCast(x_len));
        const y_hi = y +% @as(u64, @intCast(y_len));
        return x < y_hi and y < x_hi;
    }

    fn readU64(self: *VMState, ptr: u64) VMError!u64 {
        const s = try self.resolveSlice(ptr, 8, false);
        return std.mem.readInt(u64, s[0..8], .little);
    }
    fn writeU64(self: *VMState, ptr: u64, val: u64) VMError!void {
        const s = try self.resolveSlice(ptr, 8, true);
        std.mem.writeInt(u64, s[0..8], val, .little);
    }

    fn readLirString(self: *VMState, ptr: u64) VMError![]const u8 {
        if (ptr == 0) return "";
        if (ptr < 4096 or ptr >= 0x8000_0000_0000) return error.MemoryFault;
        const len_u64 = try self.readU64(ptr - 8);
        if (len_u64 > 64 * 1024 * 1024) return error.MemoryFault;
        const len: usize = @intCast(len_u64);
        if (len == 0) return "";
        return try self.resolveSlice(ptr, len, false);
    }

    fn readCString(self: *VMState, ptr: u64) VMError![]const u8 {
        if (ptr < 4096 or ptr >= 0x8000_0000_0000) return error.MemoryFault;
        // Fast path if LIR string (rodata or string_new / allocLirString)
        if (ptr >= RODATA_BASE and ptr < STACK_BASE) {
            const off: usize = @intCast(ptr - RODATA_BASE);
            if (off < self.rodata.items.len) {
                const rest = self.rodata.items[off..];
                if (std.mem.indexOfScalar(u8, rest, 0)) |nul| {
                    return rest[0..nul];
                }
            }
        }
        if (ptr >= HEAP_BASE and ptr < ARRAY_TAG) {
            self.mem_lock.lockUncancelable(util.io());
            const maybe_str: ?[]const u8 = blk_hstr: {
                if (findHeapAllocIdx(self.heap_allocs.items, ptr)) |idx| {
                    const ha = self.heap_allocs.items[idx];
                    if (!ha.freed and ptr == ha.addr + 8) {
                        const raw_len = std.mem.readInt(u64, ha.data[0..8], .little);
                        if (raw_len <= std.math.maxInt(usize)) {
                            const hdr_len: usize = @intCast(raw_len);
                            // LIR strings store a length excluding the NUL, while
                            // the allocator tracks the full physical payload.
                            if (hdr_len < ha.payload_size and ha.payload_size - hdr_len == 1 and ha.data[8 + hdr_len] == 0) {
                                const slice = ha.data[8 .. 8 + hdr_len];
                                if (std.mem.indexOfScalar(u8, slice, 0)) |nul| break :blk_hstr slice[0..nul];
                                break :blk_hstr slice;
                            }
                        }
                    }
                }
                break :blk_hstr null;
            };
            self.mem_lock.unlock(util.io());
            if (maybe_str) |s| return s;
        }
        var len: usize = 0;
        var found_nul = false;
        while (len < 65536) : (len += 1) {
            const b = try self.readU8(ptr + len);
            if (b == 0) {
                found_nul = true;
                break;
            }
        }
        if (!found_nul) return error.MemoryFault;
        return try self.resolveSlice(ptr, len, false);
    }

    fn allocLirString(self: *VMState, bytes: []const u8) VMError!u64 {
        // Store as [len:u64][bytes][NUL] so ptr - 8 == len. Keep the
        // allocator's physical capacity separately from this logical length.
        const payload_size = std.math.add(usize, bytes.len, 1) catch return error.OutOfMemory;
        if (payload_size > 256 * 1024 * 1024) return error.Trap;
        const expected_len = std.math.add(usize, payload_size, 16) catch return error.OutOfMemory;
        const p = try self.allocHeap(@intCast(payload_size));
        errdefer self.freeHeap(p) catch {};
        // Overwrite the 8-byte header at p - 8 with exact string byte length.
        self.mem_lock.lockUncancelable(util.io());
        defer self.mem_lock.unlock(util.io());
        if (findHeapAllocIdx(self.heap_allocs.items, p)) |idx| {
            const ha = self.heap_allocs.items[idx];
            if (p == ha.addr + 8 and ha.payload_size == payload_size and ha.data.len == expected_len) {
                std.mem.writeInt(u64, ha.data[0..8], @intCast(bytes.len), .little);
                if (bytes.len > 0) @memcpy(ha.data[8..][0..bytes.len], bytes);
                ha.data[8 + bytes.len] = 0;
                return p;
            }
        }
        return error.MemoryFault;
    }

    pub fn run(self: *VMState) VMError!i64 {
        // 0 would disable the guards; the limits are not optional.
        if (self.max_steps == 0) self.max_steps = DEFAULT_MAX_STEPS;
        if (self.max_wall_ms == 0) self.max_wall_ms = DEFAULT_MAX_WALL_MS;
        const main_fi = self.findFn("main") orelse return error.MissingMain;
        defer {
            self.mem_lock.lockUncancelable(util.io());
            self.main_stack.active = false;
            self.mem_lock.unlock(util.io());
        }
        const res = self.callFn(main_fi, &[_]u64{}, 0, &self.main_stack) catch |err| {
            if (err == error.Exit) return self.exit_code;
            return err;
        };
        if (self.has_exited) return self.exit_code;
        return res;
    }

    fn execThreadEntry(self: *VMState, fi: u32, arg: u64, th: *VMThread) void {
        const args = [_]u64{arg};
        th.exit_val = self.callFn(fi, &args, 0, &th.stack) catch 0;
        self.mem_lock.lockUncancelable(util.io());
        th.stack.active = false;
        self.mem_lock.unlock(util.io());
    }

    fn callFn(self: *VMState, fi: u32, args: []const u64, depth: u32, stack: *VMStack) VMError!i64 {
        if (depth >= MAX_CALL_DEPTH) return error.StackOverflow;
        if (fi >= self.module.fn_count) return error.InvalidFunction;
        const f = &self.module.fns[fi];

        // Allocate vregs and local slots
        const vreg_n = @max(@as(usize, f.vreg_count) + 4, 32);
        const local_count_with_sentinels = std.math.add(usize, @as(usize, f.total_locals), 2) catch return error.StackOverflow;
        const local_n = @max(local_count_with_sentinels, 16);
        const frame_bytes_unaligned = std.math.mul(usize, local_n, @sizeOf(u64)) catch return error.StackOverflow;
        const frame_bytes_rounded = std.math.add(usize, frame_bytes_unaligned, 15) catch return error.StackOverflow;
        const frame_bytes = frame_bytes_rounded & ~@as(usize, 15);
        if (frame_bytes > stack.data.len) return error.StackOverflow;
        const vregs = self.alloc.alloc(u64, vreg_n) catch return error.OutOfMemory;
        defer self.alloc.free(vregs);
        @memset(vregs, 0);

        const locals = self.alloc.alloc(u64, local_n) catch return error.OutOfMemory;
        defer self.alloc.free(locals);
        @memset(locals, 0);

        // Reserve virtual stack frame for addr_of / alloca
        self.mem_lock.lockUncancelable(util.io());
        const saved_stack_top = stack.top;
        const stack_end = std.math.add(usize, stack.top, frame_bytes) catch {
            self.mem_lock.unlock(util.io());
            return error.StackOverflow;
        };
        if (stack_end > stack.data.len) {
            self.mem_lock.unlock(util.io());
            return error.StackOverflow;
        }
        const frame_base_off = stack.top;
        const frame_base_vaddr = std.math.add(u64, stack.base_addr, @as(u64, @intCast(stack.top))) catch {
            self.mem_lock.unlock(util.io());
            return error.StackOverflow;
        };
        stack.top = stack_end;
        @memset(stack.data[frame_base_off..][0..frame_bytes], 0);
        self.mem_lock.unlock(util.io());
        defer {
            self.mem_lock.lockUncancelable(util.io());
            @memset(stack.data[frame_base_off..][0..frame_bytes], 0);
            stack.top = saved_stack_top;
            self.mem_lock.unlock(util.io());
        }

        // Bind incoming parameters
        var pi: usize = 0;
        while (pi < f.param_count and pi < args.len) : (pi += 1) {
            const slot = f.param_slots[pi];
            if (slot < locals.len) {
                locals[slot] = args[pi];
                if (slot > 0 and slot < f.local_addr_taken.len and f.local_addr_taken[slot]) {
                    try self.writeU64(frame_base_vaddr + (@as(u64, slot) - 1) * 8, args[pi]);
                }
            }
        }

        var cur_blk: u16 = 0;
        var prev_blk: u16 = 0;
        var phi_vals: [256]u64 = undefined;

        while (true) {
            const blk = &f.blocks[cur_blk];
            // Evaluate all leading phi nodes simultaneously using prev_blk
            var ii: usize = 0;
            var phi_count: usize = 0;
            while (ii < blk.inst_count and blk.insts[ii].op == .phi) : (ii += 1) {
                const pinst = blk.insts[ii];
                var val: u64 = 0;
                for (0..pinst.arg_count) |ai| {
                    if (pinst.phi_blocks[ai] == prev_blk) {
                        val = if (pinst.args[ai] < vregs.len) vregs[pinst.args[ai]] else 0;
                        break;
                    }
                }
                if (phi_count < phi_vals.len) {
                    phi_vals[phi_count] = val;
                    phi_count += 1;
                }
            }
            for (0..phi_count) |k| {
                const d = blk.insts[k].dest;
                if (d < vregs.len) vregs[d] = phi_vals[k];
            }

            while (ii < blk.inst_count) : (ii += 1) {
                const inst = blk.insts[ii];
                self.steps += 1;
                if (self.steps >= self.max_steps) return error.StepLimitExceeded;
                if (self.steps & 0xFFF == 0) {
                    const elapsed_ns = (std.Io.Clock.now(.awake, util.io()).nanoseconds) - self.start_ns;
                    const elapsed_ms: u64 = if (elapsed_ns <= 0) 0 else @intCast(@min(@divTrunc(elapsed_ns, std.time.ns_per_ms), std.math.maxInt(u64)));
                    if (elapsed_ms >= self.max_wall_ms) return error.WallTimeExceeded;
                }
                switch (inst.op) {
                    .nop, .struct_decl, .module_import, .phi => {},
                    .const_int => vregs[inst.dest] = @bitCast(inst.imm),
                    .const_str => vregs[inst.dest] = self.str_vaddrs[inst.str_idx],
                    .copy => vregs[inst.dest] = vregs[inst.src1],
                    .select => {
                        const cond = if (inst.src1 < vregs.len) vregs[inst.src1] else 0;
                        const false_v = if (inst.arg_count > 0 and inst.args[0] < vregs.len) vregs[inst.args[0]] else 0;
                        const true_v = if (inst.src2 < vregs.len) vregs[inst.src2] else 0;
                        if (inst.dest < vregs.len) vregs[inst.dest] = if (cond != 0) true_v else false_v;
                    },
                    .load_local => {
                        const slot_idx: u64 = if (inst.slot > 0) @as(u64, inst.slot) - 1 else 0;
                        if (inst.slot > 0 and inst.slot < f.local_addr_taken.len and f.local_addr_taken[inst.slot]) {
                            vregs[inst.dest] = try self.readU64(frame_base_vaddr + slot_idx * 8);
                        } else {
                            vregs[inst.dest] = locals[inst.slot];
                        }
                    },
                    .store_local => {
                        const slot_idx: u64 = if (inst.slot > 0) @as(u64, inst.slot) - 1 else 0;
                        if (inst.slot > 0 and inst.slot < f.local_addr_taken.len and f.local_addr_taken[inst.slot]) {
                            try self.writeU64(frame_base_vaddr + slot_idx * 8, vregs[inst.src1]);
                        } else {
                            locals[inst.slot] = vregs[inst.src1];
                        }
                    },
                    .addr_of => vregs[inst.dest] = frame_base_vaddr + (if (inst.slot > 0) @as(u64, inst.slot) - 1 else 0) * 8,
                    // Branchless fixed-array bounds check. Unsigned, so a
                    // negative index (which arrives as a huge u64) traps too.
                    .bounds_check => if (vregs[inst.src1] >= vregs[inst.src2]) return error.Trap,
                    // Region registration. The VM has no mmap backing and no
                    // region directory: every VM access goes through the
                    // byte-addressed frame/heap model already, so registering
                    // is a no-op and the return value reports success.
                    .register_region, .unregister_region => vregs[inst.dest] = 1,
                    // @gemm_f64: reference implementation. Deliberately the
                    // plain triple loop - the VM exists to define semantics,
                    // not to be fast - and every access goes through
                    // readU64/writeU64, so an out-of-range buffer traps in the
                    // VM exactly where the native kernel's span check traps.
                    .call_vnni_dot => vregs[inst.dest] = try self.vnniDotU8I8(
                        vregs[inst.args[0]],
                        vregs[inst.args[1]],
                        @bitCast(vregs[inst.args[2]]),
                    ),
                    // @wgmma is NVPTX-only by construction (the host backends
                    // reject it at compile time); reaching it here means a
                    // hand-built module, and the honest answer is a trap,
                    // never a fabricated fragment computation.
                    .call_wgmma_mma, .call_cluster_sync, .call_dsmem_map, .call_dsmem_store_f32, .call_dsmem_load_f32 => return error.Trap,
                    .gemm_f64 => vregs[inst.dest] = try self.gemmF64(
                        vregs[inst.args[0]],
                        vregs[inst.args[1]],
                        vregs[inst.args[2]],
                        @bitCast(vregs[inst.args[3]]),
                        @bitCast(vregs[inst.args[4]]),
                        @bitCast(vregs[inst.args[5]]),
                        vregs[inst.args[6]],
                    ),
                    // @ce_head_f64: reference implementation (see ceHeadF64).
                    .ce_head_f64 => vregs[inst.dest] = try self.ceHeadF64(
                        vregs[inst.args[0]],
                        vregs[inst.args[1]],
                        vregs[inst.args[2]],
                        vregs[inst.args[3]],
                        vregs[inst.args[4]],
                        @bitCast(vregs[inst.args[5]]),
                        vregs[inst.args[6]],
                    ),
                    .swiglu_fwd_f64 => vregs[inst.dest] = try self.swigluFwdF64(
                        vregs[inst.args[0]],
                        vregs[inst.args[1]],
                        vregs[inst.args[2]],
                        @bitCast(vregs[inst.args[3]]),
                    ),
                    .swiglu_bwd_f64 => vregs[inst.dest] = try self.swigluBwdF64(
                        vregs[inst.args[0]],
                        vregs[inst.args[1]],
                        vregs[inst.args[2]],
                        vregs[inst.args[3]],
                        vregs[inst.args[4]],
                        @bitCast(vregs[inst.args[5]]),
                    ),
                    .dwconv1d_fwd_f64 => vregs[inst.dest] = try self.dwconv1dFwdF64(
                        vregs[inst.args[0]],
                        vregs[inst.args[1]],
                        vregs[inst.args[2]],
                        @bitCast(vregs[inst.args[3]]),
                        @bitCast(vregs[inst.args[4]]),
                        @bitCast(vregs[inst.args[5]]),
                    ),
                    .dwconv1d_bwd_f64 => vregs[inst.dest] = try self.dwconv1dBwdF64(
                        vregs[inst.args[0]],
                        vregs[inst.args[1]],
                        vregs[inst.args[2]],
                        vregs[inst.args[3]],
                        vregs[inst.args[4]],
                        @bitCast(vregs[inst.args[5]]),
                        vregs[inst.args[6]],
                    ),
                    .win_attn_fwd_f64 => vregs[inst.dest] = try self.winAttnFwdF64(
                        vregs[inst.args[0]],
                        vregs[inst.args[1]],
                        vregs[inst.args[2]],
                        vregs[inst.args[3]],
                        @bitCast(vregs[inst.args[4]]),
                        vregs[inst.args[5]],
                    ),
                    .win_attn_bwd_f64 => vregs[inst.dest] = try self.winAttnBwdF64(
                        vregs[inst.args[0]],
                        @bitCast(vregs[inst.args[1]]),
                        vregs[inst.args[2]],
                    ),
                    .alloca => {
                        const base_slot_addr = frame_base_vaddr + (if (inst.slot > 0) @as(u64, inst.slot) - 1 else 0) * 8;
                        // Extra bytes beyond total_locals? Reserve from stack arena cleanly!
                        self.mem_lock.lockUncancelable(util.io());
                        const requested: u64 = @intCast(@max(inst.imm, 8));
                        if (requested > @as(u64, @intCast(std.math.maxInt(usize)))) {
                            self.mem_lock.unlock(util.io());
                            return error.StackOverflow;
                        }
                        const sz: usize = @intCast(requested);
                        const rounded = std.math.add(usize, sz, 15) catch {
                            self.mem_lock.unlock(util.io());
                            return error.StackOverflow;
                        };
                        const aligned = rounded & ~@as(usize, 15);
                        const alloca_end = std.math.add(usize, stack.top, aligned) catch {
                            self.mem_lock.unlock(util.io());
                            return error.StackOverflow;
                        };
                        if (alloca_end > stack.data.len) {
                            self.mem_lock.unlock(util.io());
                            return error.StackOverflow;
                        }
                        const a_off = stack.top;
                        const a_vaddr = std.math.add(u64, stack.base_addr, @as(u64, @intCast(stack.top))) catch {
                            self.mem_lock.unlock(util.io());
                            return error.StackOverflow;
                        };
                        stack.top = alloca_end;
                        @memset(stack.data[a_off..][0..aligned], 0);
                        self.mem_lock.unlock(util.io());
                        _ = base_slot_addr;
                        vregs[inst.dest] = a_vaddr;
                    },
                    .deref_load => vregs[inst.dest] = try self.readU64(vregs[inst.src1]),
                    .deref_store => try self.writeU64(vregs[inst.src1], vregs[inst.src2]),
                    .field_access => vregs[inst.dest] = try self.readU64(vregs[inst.src1] +% inst.field_offset),
                    .field_store => try self.writeU64(vregs[inst.src1] +% inst.field_offset, vregs[inst.src2]),
                    .load_mem => vregs[inst.dest] = try self.readU64(vregs[inst.src1]),
                    .store_mem => try self.writeU64(vregs[inst.src1], vregs[inst.src2]),
                    .add => vregs[inst.dest] = vregs[inst.src1] +% vregs[inst.src2],
                    .sub => vregs[inst.dest] = vregs[inst.src1] -% vregs[inst.src2],
                    .mul => vregs[inst.dest] = vregs[inst.src1] *% vregs[inst.src2],
                    .div => {
                        const a: i64 = @bitCast(vregs[inst.src1]);
                        const b: i64 = @bitCast(vregs[inst.src2]);
                        if (b == 0 or (a == std.math.minInt(i64) and b == -1)) return error.Trap;
                        vregs[inst.dest] = @bitCast(@divTrunc(a, b));
                    },
                    .udiv => {
                        if (vregs[inst.src2] == 0) return error.Trap;
                        vregs[inst.dest] = vregs[inst.src1] / vregs[inst.src2];
                    },
                    .mod => {
                        const a: i64 = @bitCast(vregs[inst.src1]);
                        const b: i64 = @bitCast(vregs[inst.src2]);
                        if (b == 0 or (a == std.math.minInt(i64) and b == -1)) return error.Trap;
                        vregs[inst.dest] = @bitCast(@rem(a, b));
                    },
                    .umod => {
                        if (vregs[inst.src2] == 0) return error.Trap;
                        vregs[inst.dest] = vregs[inst.src1] % vregs[inst.src2];
                    },
                    .shl => {
                        const sh = vregs[inst.src2];
                        if (sh >= 64) return error.Trap;
                        vregs[inst.dest] = vregs[inst.src1] << @intCast(sh);
                    },
                    .shr => {
                        const sh = vregs[inst.src2];
                        if (sh >= 64) return error.Trap;
                        const a: i64 = @bitCast(vregs[inst.src1]);
                        vregs[inst.dest] = @bitCast(a >> @intCast(sh));
                    },
                    .ushr => {
                        const sh = vregs[inst.src2];
                        if (sh >= 64) return error.Trap;
                        vregs[inst.dest] = vregs[inst.src1] >> @intCast(sh);
                    },
                    .bit_and => vregs[inst.dest] = vregs[inst.src1] & vregs[inst.src2],
                    .bit_or => vregs[inst.dest] = vregs[inst.src1] | vregs[inst.src2],
                    .bit_xor => vregs[inst.dest] = vregs[inst.src1] ^ vregs[inst.src2],
                    .bit_not => vregs[inst.dest] = ~vregs[inst.src1],
                    .neg => {
                        const a: i64 = @bitCast(vregs[inst.src1]);
                        vregs[inst.dest] = @bitCast(-%a);
                    },
                    .logic_not => vregs[inst.dest] = if (vregs[inst.src1] == 0) 1 else 0,
                    .sext8 => {
                        const b: i8 = @bitCast(@as(u8, @truncate(vregs[inst.src1])));
                        vregs[inst.dest] = @bitCast(@as(i64, b));
                    },
                    .sext16 => {
                        const b: i16 = @bitCast(@as(u16, @truncate(vregs[inst.src1])));
                        vregs[inst.dest] = @bitCast(@as(i64, b));
                    },
                    .sext32 => {
                        const b: i32 = @bitCast(@as(u32, @truncate(vregs[inst.src1])));
                        vregs[inst.dest] = @bitCast(@as(i64, b));
                    },
                    .zext8 => vregs[inst.dest] = vregs[inst.src1] & 0xFF,
                    .zext16 => vregs[inst.dest] = vregs[inst.src1] & 0xFFFF,
                    .zext32 => vregs[inst.dest] = vregs[inst.src1] & 0xFFFF_FFFF,
                    .cmp_eq => vregs[inst.dest] = @intFromBool(vregs[inst.src1] == vregs[inst.src2]),
                    .cmp_ne => vregs[inst.dest] = @intFromBool(vregs[inst.src1] != vregs[inst.src2]),
                    .cmp_lt => vregs[inst.dest] = @intFromBool(@as(i64, @bitCast(vregs[inst.src1])) < @as(i64, @bitCast(vregs[inst.src2]))),
                    .cmp_le => vregs[inst.dest] = @intFromBool(@as(i64, @bitCast(vregs[inst.src1])) <= @as(i64, @bitCast(vregs[inst.src2]))),
                    .cmp_gt => vregs[inst.dest] = @intFromBool(@as(i64, @bitCast(vregs[inst.src1])) > @as(i64, @bitCast(vregs[inst.src2]))),
                    .cmp_ge => vregs[inst.dest] = @intFromBool(@as(i64, @bitCast(vregs[inst.src1])) >= @as(i64, @bitCast(vregs[inst.src2]))),
                    .ucmp_lt => vregs[inst.dest] = @intFromBool(vregs[inst.src1] < vregs[inst.src2]),
                    .ucmp_le => vregs[inst.dest] = @intFromBool(vregs[inst.src1] <= vregs[inst.src2]),
                    .ucmp_gt => vregs[inst.dest] = @intFromBool(vregs[inst.src1] > vregs[inst.src2]),
                    .ucmp_ge => vregs[inst.dest] = @intFromBool(vregs[inst.src1] >= vregs[inst.src2]),
                    .fadd => vregs[inst.dest] = @bitCast(@as(f64, @bitCast(vregs[inst.src1])) + @as(f64, @bitCast(vregs[inst.src2]))),
                    .fmadd => vregs[inst.dest] = @bitCast(@mulAdd(f64, @as(f64, @bitCast(vregs[inst.src1])), @as(f64, @bitCast(vregs[inst.src2])), @as(f64, @bitCast(vregs[@intCast(inst.imm)])))),
                    .fsub => vregs[inst.dest] = @bitCast(@as(f64, @bitCast(vregs[inst.src1])) - @as(f64, @bitCast(vregs[inst.src2]))),
                    .fmul => vregs[inst.dest] = @bitCast(@as(f64, @bitCast(vregs[inst.src1])) * @as(f64, @bitCast(vregs[inst.src2]))),
                    .fdiv => vregs[inst.dest] = @bitCast(@as(f64, @bitCast(vregs[inst.src1])) / @as(f64, @bitCast(vregs[inst.src2]))),
                    .fneg => vregs[inst.dest] = @bitCast(-@as(f64, @bitCast(vregs[inst.src1]))),
                    .fcmp_eq => vregs[inst.dest] = @intFromBool(@as(f64, @bitCast(vregs[inst.src1])) == @as(f64, @bitCast(vregs[inst.src2]))),
                    .fcmp_ne => vregs[inst.dest] = @intFromBool(@as(f64, @bitCast(vregs[inst.src1])) != @as(f64, @bitCast(vregs[inst.src2]))),
                    .fcmp_lt => vregs[inst.dest] = @intFromBool(@as(f64, @bitCast(vregs[inst.src1])) < @as(f64, @bitCast(vregs[inst.src2]))),
                    .fcmp_le => vregs[inst.dest] = @intFromBool(@as(f64, @bitCast(vregs[inst.src1])) <= @as(f64, @bitCast(vregs[inst.src2]))),
                    .fcmp_gt => vregs[inst.dest] = @intFromBool(@as(f64, @bitCast(vregs[inst.src1])) > @as(f64, @bitCast(vregs[inst.src2]))),
                    .fcmp_ge => vregs[inst.dest] = @intFromBool(@as(f64, @bitCast(vregs[inst.src1])) >= @as(f64, @bitCast(vregs[inst.src2]))),
                    .itof => vregs[inst.dest] = @bitCast(@as(f64, @floatFromInt(@as(i64, @bitCast(vregs[inst.src1]))))),
                    .uitof => vregs[inst.dest] = @bitCast(@as(f64, @floatFromInt(vregs[inst.src1]))),
                    // Bit reinterpretation: the VM keeps an f64 as its IEEE
                    // bits in a u64 vreg already, so both directions are the
                    // identity.
                    .f64_to_bits, .f64_from_bits => vregs[inst.dest] = vregs[inst.args[0]],
                    .ftoi => {
                        const fv: f64 = @bitCast(vregs[inst.src1]);
                        if (std.math.isNan(fv) or fv < -9223372036854775808.0 or fv >= 9223372036854775808.0) return error.Trap;
                        vregs[inst.dest] = @bitCast(@as(i64, @intFromFloat(fv)));
                    },
                    .ftou => {
                        const fv: f64 = @bitCast(vregs[inst.src1]);
                        if (std.math.isNan(fv) or fv < 0.0 or fv >= 18446744073709551616.0) return error.Trap;
                        vregs[inst.dest] = @intFromFloat(fv);
                    },
                    .f64_to_f32 => {
                        const f32v: f32 = @floatCast(@as(f64, @bitCast(vregs[inst.src1])));
                        vregs[inst.dest] = @as(u32, @bitCast(f32v));
                    },
                    .f32_to_f64 => {
                        const f32v: f32 = @bitCast(@as(u32, @truncate(vregs[inst.src1])));
                        vregs[inst.dest] = @bitCast(@as(f64, f32v));
                    },
                    .jump => {
                        prev_blk = cur_blk;
                        cur_blk = inst.target_block;
                        break;
                    },
                    .cond_jump => {
                        prev_blk = cur_blk;
                        cur_blk = if (vregs[inst.src1] != 0) inst.target_block else inst.alt_block;
                        break;
                    },
                    .ret => return @bitCast(vregs[inst.src1]),
                    .unreachable_trap => return error.Trap,
                    .fn_addr => vregs[inst.dest] = FN_TAG + @as(u64, @intCast(inst.callee_fn_idx)),
                    .call => {
                        var cargs: [8]u64 = undefined;
                        for (0..inst.arg_count) |ai| cargs[ai] = vregs[inst.args[ai]];
                        const target_fi: u32 = if (inst.callee_fn_idx >= 0)
                            @intCast(inst.callee_fn_idx)
                        else blk_c: {
                            const csrc = self.module.sourceFor(inst.fn_source_id, self.source);
                            const cname = csrc[inst.fn_name_start..][0..inst.fn_name_len];
                            break :blk_c self.findFn(cname) orelse return error.InvalidFunction;
                        };
                        // An extern "C" callee has no IR body for the VM to
                        // run; the C11 backend is the one that links it.
                        // Trap loudly instead of returning a fabricated 0.
                        if (self.module.fns[target_fi].accel.is_extern) return error.Trap;
                        const rv = try self.callFn(target_fi, cargs[0..inst.arg_count], depth + 1, stack);
                        if (inst.dest != 0) vregs[inst.dest] = @bitCast(rv);
                    },
                    .call_vec_exp_sum => {
                        if (inst.callee_fn_idx < 0 or @as(u32, @intCast(inst.callee_fn_idx)) >= self.module.fn_count) return error.InvalidFunction;
                        const src = vregs[inst.args[0]];
                        const dst = vregs[inst.args[1]];
                        const shift: f64 = @bitCast(vregs[inst.args[2]]);
                        const n: i64 = @bitCast(vregs[inst.args[3]]);
                        const count: u64 = if (n > 0) @intCast(n) else 0;
                        if (count > std.math.maxInt(u64) / 8) return error.Trap;
                        const exp_fi: u32 = @intCast(inst.callee_fn_idx);
                        var total: f64 = 0.0;
                        var i: u64 = 0;
                        while (i < count) : (i += 1) {
                            const offset = std.math.mul(u64, i, 8) catch return error.Trap;
                            const src_addr = std.math.add(u64, src, offset) catch return error.Trap;
                            const dst_addr = std.math.add(u64, dst, offset) catch return error.Trap;
                            const x: f64 = @bitCast(try self.readU64(src_addr));
                            const exp_arg = [_]u64{@bitCast(x - shift)};
                            const exp_bits: u64 = @bitCast(try self.callFn(exp_fi, &exp_arg, depth + 1, stack));
                            const e: f64 = @bitCast(exp_bits);
                            try self.writeU64(dst_addr, exp_bits);
                            total += e;
                        }
                        if (inst.dest != 0) vregs[inst.dest] = @bitCast(total);
                    },
                    .call_indirect => {
                        const target = vregs[inst.src1];
                        if (target < FN_TAG or target >= FN_TAG + self.module.fn_count) return error.MemoryFault;
                        const target_fi: u32 = @intCast(target - FN_TAG);
                        if (!self.fn_addr_taken[target_fi]) return error.MemoryFault;
                        const target_fn = &self.module.fns[target_fi];
                        if (target_fn.accel.is_extern) return error.Trap;
                        if (target_fn.param_count != inst.arg_count) return error.MemoryFault;
                        var cargs: [8]u64 = undefined;
                        for (0..inst.arg_count) |ai| cargs[ai] = vregs[inst.args[ai]];
                        const rv = try self.callFn(target_fi, cargs[0..inst.arg_count], depth + 1, stack);
                        if (inst.dest != 0) vregs[inst.dest] = @bitCast(rv);
                    },
                    else => try self.execBuiltin(inst, vregs),
                }
            }
        }
    }

    fn execBuiltin(self: *VMState, inst: IRInst, vregs: []u64) VMError!void {
        var b: [128]u8 = undefined;
        switch (inst.op) {
            .call_print, .call_println => {
                const s = try self.readLirString(vregs[inst.args[0]]);
                self.writeOut(s);
                if (inst.op == .call_println) self.writeOut("\n");
            },
            .call_print_int => {
                const iv: i64 = @bitCast(vregs[inst.args[0]]);
                const txt = std.fmt.bufPrint(&b, "{d}\n", .{iv}) catch "";
                self.writeOut(txt);
            },
            .call_print_float, .call_println_float => {
                const s = formatLirFloat(&b, vregs[inst.args[0]]);
                self.writeOut(s);
                if (inst.op == .call_println_float) self.writeOut("\n");
            },
            .call_printptr => {
                const iv: i64 = @bitCast(vregs[inst.args[0]]);
                const txt = std.fmt.bufPrint(&b, "{d}\n", .{iv}) catch "";
                self.writeOut(txt);
            },
            .call_float_to_string => {
                const s = formatLirFloat(&b, vregs[inst.args[0]]);
                vregs[inst.dest] = try self.allocLirString(s);
            },
            .call_string_to_float => {
                const s = try self.readLirString(vregs[inst.args[0]]);
                const fv = std.fmt.parseFloat(f64, std.mem.trim(u8, s, " \t\r\n")) catch 0.0;
                vregs[inst.dest] = @bitCast(fv);
            },
            .call_sqrt => vregs[inst.dest] = @bitCast(@sqrt(@as(f64, @bitCast(vregs[inst.args[0]])))),
            .call_fmin => vregs[inst.dest] = @bitCast(@min(@as(f64, @bitCast(vregs[inst.args[0]])), @as(f64, @bitCast(vregs[inst.args[1]])))),
            .call_fmax => vregs[inst.dest] = @bitCast(@max(@as(f64, @bitCast(vregs[inst.args[0]])), @as(f64, @bitCast(vregs[inst.args[1]])))),
            .call_vec_axpy => {
                if (inst.imm == 5) {
                    const dst = vregs[inst.args[0]];
                    const a = vregs[inst.args[1]];
                    const bptr = vregs[inst.args[2]];
                    const n: i64 = @bitCast(vregs[inst.args[3]]);
                    var i: u64 = 0;
                    const count: u64 = if (n > 0) @intCast(n) else 0;
                    while (i < count) : (i += 1) {
                        const offset = std.math.mul(u64, i, 8) catch return error.Trap;
                        const dp = std.math.add(u64, dst, offset) catch return error.Trap;
                        const ap = std.math.add(u64, a, offset) catch return error.Trap;
                        const bp = std.math.add(u64, bptr, offset) catch return error.Trap;
                        const av: f64 = @bitCast(try self.readU64(ap));
                        const bv: f64 = @bitCast(try self.readU64(bp));
                        try self.writeU64(dp, @bitCast(av + bv));
                    }
                } else {
                    const dst = vregs[inst.args[0]];
                    const scale: f64 = @bitCast(vregs[inst.args[1]]);
                    const x = vregs[inst.args[2]];
                    const scaled = inst.imm == 4;
                    const scale2: f64 = if (scaled) @bitCast(vregs[inst.args[3]]) else 1.0;
                    const n_arg: usize = if (scaled) 4 else 3;
                    const n: i64 = @bitCast(vregs[inst.args[n_arg]]);
                    var i: u64 = 0;
                    const count: u64 = if (n > 0) @intCast(n) else 0;
                    while (i < count) : (i += 1) {
                        const offset = std.math.mul(u64, i, 8) catch return error.Trap;
                        const dp = std.math.add(u64, dst, offset) catch return error.Trap;
                        const xp = std.math.add(u64, x, offset) catch return error.Trap;
                        const dv: f64 = @bitCast(try self.readU64(dp));
                        const xv: f64 = @bitCast(try self.readU64(xp));
                        const product = scale * xv;
                        const contribution = if (scaled) product * scale2 else product;
                        try self.writeU64(dp, @bitCast(dv + contribution));
                    }
                }
                if (inst.dest != 0) vregs[inst.dest] = 0;
            },
            .call_vec_dot => {
                const a = vregs[inst.args[0]];
                const vb = vregs[inst.args[1]];
                const scaled = inst.imm == 3;
                const scale: f64 = if (scaled) @bitCast(vregs[inst.args[2]]) else 1.0;
                const n_arg: usize = if (scaled) 3 else 2;
                const n: i64 = @bitCast(vregs[inst.args[n_arg]]);
                var sum: f64 = 0.0;
                var i: u64 = 0;
                const count: u64 = if (n > 0) @intCast(n) else 0;
                while (i < count) : (i += 1) {
                    const offset = std.math.mul(u64, i, 8) catch return error.Trap;
                    const ap = std.math.add(u64, a, offset) catch return error.Trap;
                    const bp = std.math.add(u64, vb, offset) catch return error.Trap;
                    const av: f64 = @bitCast(try self.readU64(ap));
                    const bv: f64 = @bitCast(try self.readU64(bp));
                    const product = if (scaled) (scale * av) * bv else av * bv;
                    sum = sum + product;
                }
                if (inst.dest != 0) vregs[inst.dest] = @bitCast(sum);
            },
            .call_fabs => vregs[inst.dest] = @bitCast(@abs(@as(f64, @bitCast(vregs[inst.args[0]])))),
            .call_floor => vregs[inst.dest] = @bitCast(@floor(@as(f64, @bitCast(vregs[inst.args[0]])))),
            .call_ceil => vregs[inst.dest] = @bitCast(@ceil(@as(f64, @bitCast(vregs[inst.args[0]])))),
            .call_round => vregs[inst.dest] = @bitCast(@round(@as(f64, @bitCast(vregs[inst.args[0]])))),
            .call_sin => vregs[inst.dest] = @bitCast(@sin(@as(f64, @bitCast(vregs[inst.args[0]])))),
            .call_cos => vregs[inst.dest] = @bitCast(@cos(@as(f64, @bitCast(vregs[inst.args[0]])))),
            .call_popcount => vregs[inst.dest] = @popCount(vregs[inst.args[0]]),
            .call_clz => vregs[inst.dest] = @clz(vregs[inst.args[0]]),
            .call_ctz => vregs[inst.dest] = @ctz(vregs[inst.args[0]]),
            .call_bswap => vregs[inst.dest] = @byteSwap(vregs[inst.args[0]]),
            .call_atomic_add => {
                const cur: i64 = @bitCast(try self.readU64(vregs[inst.args[0]]));
                const addv: i64 = @bitCast(vregs[inst.args[1]]);
                try self.writeU64(vregs[inst.args[0]], @bitCast(cur +% addv));
                vregs[inst.dest] = @bitCast(cur);
            },
            .call_atomic_cas => {
                const cur = try self.readU64(vregs[inst.args[0]]);
                if (cur == vregs[inst.args[1]]) {
                    try self.writeU64(vregs[inst.args[0]], vregs[inst.args[2]]);
                    vregs[inst.dest] = 1;
                } else {
                    vregs[inst.dest] = 0;
                }
            },
            .call_malloc => vregs[inst.dest] = try self.allocHeap(@bitCast(vregs[inst.args[0]])),
            .call_free => try self.freeHeap(vregs[inst.args[0]]),
            .call_ptr_add => vregs[inst.dest] = vregs[inst.args[0]] +% vregs[inst.args[1]],
            .call_read_byte => vregs[inst.dest] = try self.readU8(vregs[inst.args[0]]),
            .call_write_byte => try self.writeU8(vregs[inst.args[0]], @truncate(vregs[inst.args[1]])),
            .call_read_u32 => vregs[inst.dest] = try self.readU32(vregs[inst.args[0]]),
            .call_write_u32 => try self.writeU32(vregs[inst.args[0]], @truncate(vregs[inst.args[1]])),
            // bounds_hoist_guard: the native backend proves here that
            // [start, start+len) lies inside one live chunk, and then runs the
            // loop's accesses unchecked. The VM keeps its own per-access
            // checks, so the guard is redundant for it — but it must still
            // reproduce the trap a native run would raise, so the two backends
            // stay differentially equivalent. A negative length traps, exactly
            // as __lir_chk_ptr_n does.
            .bounds_hoist_guard => {
                const len_i: i64 = if (inst.arg_count >= 2) @bitCast(vregs[inst.args[1]]) else inst.imm;
                if (len_i < 0) return error.Trap;
                const len: usize = @intCast(len_i);
                _ = try self.resolveSlice(vregs[inst.args[0]], len, false);
            },
            .call_read_u64 => vregs[inst.dest] = try self.readU64(vregs[inst.args[0]]),
            .call_write_u64 => try self.writeU64(vregs[inst.args[0]], vregs[inst.args[1]]),
            .call_memcpy => {
                const n_i: i64 = @bitCast(vregs[inst.args[2]]);
                if (n_i < 0) return error.Trap;
                if (n_i > 0) {
                    const n: usize = @intCast(n_i);
                    const dst = try self.resolveSlice(vregs[inst.args[0]], n, true);
                    const src_s = try self.resolveSlice(vregs[inst.args[1]], n, false);
                    std.mem.copyForwards(u8, dst, src_s);
                }
                if (inst.dest != 0) vregs[inst.dest] = vregs[inst.args[0]];
            },
            .call_memset => {
                const n_i: i64 = @bitCast(vregs[inst.args[2]]);
                if (n_i < 0) return error.Trap;
                if (n_i > 0) {
                    const dst = try self.resolveSlice(vregs[inst.args[0]], @intCast(n_i), true);
                    @memset(dst, @truncate(vregs[inst.args[1]]));
                }
                if (inst.dest != 0) vregs[inst.dest] = vregs[inst.args[0]];
            },
            .call_sha256 => {
                // @sha256(data, len, out): out[0..32] = SHA-256(data[0..len]).
                const n_i: i64 = @bitCast(vregs[inst.args[1]]);
                if (n_i < 0) return error.Trap;
                const n: usize = @intCast(n_i);
                const data = try self.resolveSlice(vregs[inst.args[0]], n, false);
                const out = try self.resolveSlice(vregs[inst.args[2]], 32, true);
                var hasher = std.crypto.hash.sha2.Sha256.init(.{});
                hasher.update(data);
                var digest: [32]u8 = undefined;
                hasher.final(&digest);
                @memcpy(out[0..32], digest[0..]);
            },
            .call_secure_zero => {
                const n_i: i64 = @bitCast(vregs[inst.args[1]]);
                if (n_i < 0) return error.Trap;
                if (n_i > 0) {
                    const dst = try self.resolveSlice(vregs[inst.args[0]], @intCast(n_i), true);
                    @memset(dst, 0);
                }
            },
            .call_const_time_eq => {
                const n_i: i64 = @bitCast(vregs[inst.args[2]]);
                if (n_i < 0) return error.Trap;
                if (n_i == 0) {
                    vregs[inst.dest] = 1;
                    return;
                }
                const n: usize = @intCast(n_i);
                const sa = try self.resolveSlice(vregs[inst.args[0]], n, false);
                const sb = try self.resolveSlice(vregs[inst.args[1]], n, false);
                var diff: u8 = 0;
                for (sa, sb) |ca, cb| diff |= ca ^ cb;
                vregs[inst.dest] = @intFromBool(diff == 0);
            },
            .call_checked_add => {
                const a: i64 = @bitCast(vregs[inst.args[0]]);
                const bv: i64 = @bitCast(vregs[inst.args[1]]);
                const res = std.math.add(i64, a, bv) catch return error.Trap;
                vregs[inst.dest] = @bitCast(res);
            },
            .call_checked_sub => {
                const a: i64 = @bitCast(vregs[inst.args[0]]);
                const bv: i64 = @bitCast(vregs[inst.args[1]]);
                const res = std.math.sub(i64, a, bv) catch return error.Trap;
                vregs[inst.dest] = @bitCast(res);
            },
            .call_checked_mul => {
                const a: i64 = @bitCast(vregs[inst.args[0]]);
                const bv: i64 = @bitCast(vregs[inst.args[1]]);
                const res = std.math.mul(i64, a, bv) catch return error.Trap;
                vregs[inst.dest] = @bitCast(res);
            },
            .call_random_u64 => vregs[inst.dest] = util.randomU64(),
            .call_random_bytes => {
                const n_i: i64 = @bitCast(vregs[inst.args[1]]);
                if (n_i < 0) return error.Trap;
                if (n_i > 0) {
                    const dst = try self.resolveSlice(vregs[inst.args[0]], @intCast(n_i), true);
                    std.Io.random(util.io(), dst);
                }
                vregs[inst.dest] = vregs[inst.args[1]];
            },
            .call_assert => {
                if (vregs[inst.args[0]] == 0) {
                    self.writeErr("assertion failed\n");
                    return error.Trap;
                }
            },
            .call_assert_eq => {
                if (vregs[inst.args[0]] != vregs[inst.args[1]]) {
                    self.writeErr("assert_eq failed\n");
                    return error.Trap;
                }
            },
            .call_panic => {
                const msg = try self.readLirString(vregs[inst.args[0]]);
                self.writeErr(msg);
                self.writeErr("\n");
                return error.Trap;
            },
            .call_exit => {
                self.has_exited = true;
                self.exit_code = @truncate(@as(i64, @bitCast(vregs[inst.args[0]])));
                return error.Exit;
            },
            .call_string_len => {
                const s = try self.readLirString(vregs[inst.args[0]]);
                vregs[inst.dest] = @intCast(s.len);
            },
            .call_string_new => {
                const ptr = vregs[inst.args[0]];
                const n_i: i64 = if (inst.arg_count >= 2) @bitCast(vregs[inst.args[1]]) else blk_slen: {
                    const cs = try self.readCString(ptr);
                    break :blk_slen @intCast(cs.len);
                };
                if (n_i < 0) return error.Trap;
                const s = try self.resolveSlice(ptr, @intCast(n_i), false);
                vregs[inst.dest] = try self.allocLirString(s);
            },
            .call_string_sub, .call_string_slice => {
                const s = try self.readLirString(vregs[inst.args[0]]);
                const st_i: i64 = @bitCast(vregs[inst.args[1]]);
                const ln_i: i64 = @bitCast(vregs[inst.args[2]]);
                if (st_i < 0 or ln_i <= 0 or @as(usize, @intCast(st_i)) >= s.len) {
                    vregs[inst.dest] = try self.allocLirString("");
                } else {
                    const st: usize = @intCast(st_i);
                    const ln: usize = if (inst.op == .call_string_sub)
                        @min(@as(usize, @intCast(ln_i)), s.len - st)
                    else
                        @min(@max(@as(usize, @intCast(ln_i)), st) - st, s.len - st);
                    vregs[inst.dest] = try self.allocLirString(s[st..][0..ln]);
                }
            },
            .call_string_char_at => {
                const s = try self.readLirString(vregs[inst.args[0]]);
                const idx_i: i64 = @bitCast(vregs[inst.args[1]]);
                if (idx_i < 0 or @as(usize, @intCast(idx_i)) >= s.len) return error.Trap;
                vregs[inst.dest] = s[@intCast(idx_i)];
            },
            .call_string_eq => {
                const sa = try self.readLirString(vregs[inst.args[0]]);
                const sb = try self.readLirString(vregs[inst.args[1]]);
                vregs[inst.dest] = @intFromBool(std.mem.eql(u8, sa, sb));
            },
            .call_string_concat => {
                const sa = try self.readLirString(vregs[inst.args[0]]);
                const sb = try self.readLirString(vregs[inst.args[1]]);
                const total_len = std.math.add(usize, sa.len, sb.len) catch return error.OutOfMemory;
                const combined = self.alloc.alloc(u8, total_len) catch return error.OutOfMemory;
                defer self.alloc.free(combined);
                @memcpy(combined[0..sa.len], sa);
                @memcpy(combined[sa.len..], sb);
                vregs[inst.dest] = try self.allocLirString(combined);
            },
            .call_string_split => {
                const s = try self.readLirString(vregs[inst.args[0]]);
                const delim = try self.readLirString(vregs[inst.args[1]]);
                self.mem_lock.lockUncancelable(util.io());
                const arr_idx = self.arrays.items.len;
                self.arrays.append(self.alloc, .{}) catch {
                    self.mem_lock.unlock(util.io());
                    return error.OutOfMemory;
                };
                self.mem_lock.unlock(util.io());
                if (delim.len == 0) {
                    const sp = try self.allocLirString(s);
                    try self.arrays.items[arr_idx].items.append(self.alloc, sp);
                } else {
                    var it = std.mem.splitSequence(u8, s, delim);
                    while (it.next()) |part| {
                        const sp = try self.allocLirString(part);
                        try self.arrays.items[arr_idx].items.append(self.alloc, sp);
                    }
                }
                vregs[inst.dest] = ARRAY_TAG + arr_idx;
            },
            .call_int_to_string => {
                const iv: i64 = @bitCast(vregs[inst.args[0]]);
                const txt = std.fmt.bufPrint(&b, "{d}", .{iv}) catch "0";
                vregs[inst.dest] = try self.allocLirString(txt);
            },
            .call_string_to_int => {
                const s = try self.readLirString(vregs[inst.args[0]]);
                const iv = std.fmt.parseInt(i64, std.mem.trim(u8, s, " \t\r\n"), 10) catch 0;
                vregs[inst.dest] = @bitCast(iv);
            },
            .call_array_new => {
                self.mem_lock.lockUncancelable(util.io());
                const id = self.arrays.items.len;
                self.arrays.append(self.alloc, .{}) catch {
                    self.mem_lock.unlock(util.io());
                    return error.OutOfMemory;
                };
                self.mem_lock.unlock(util.io());
                vregs[inst.dest] = ARRAY_TAG + id;
            },
            .call_array_push => {
                const id = try self.checkArrayId(vregs[inst.args[0]]);
                try self.arrays.items[id].items.append(self.alloc, vregs[inst.args[1]]);
            },
            .call_array_get => {
                const id = try self.checkArrayId(vregs[inst.args[0]]);
                const idx_i: i64 = @bitCast(vregs[inst.args[1]]);
                if (idx_i < 0 or @as(usize, @intCast(idx_i)) >= self.arrays.items[id].items.items.len) return error.Trap;
                vregs[inst.dest] = self.arrays.items[id].items.items[@intCast(idx_i)];
            },
            .call_array_set => {
                const id = try self.checkArrayId(vregs[inst.args[0]]);
                const idx_i: i64 = @bitCast(vregs[inst.args[1]]);
                if (idx_i < 0 or @as(usize, @intCast(idx_i)) >= self.arrays.items[id].items.items.len) return error.Trap;
                self.arrays.items[id].items.items[@intCast(idx_i)] = vregs[inst.args[2]];
                if (inst.dest != 0) vregs[inst.dest] = vregs[inst.args[2]];
            },
            .call_array_len => {
                const id = try self.checkArrayId(vregs[inst.args[0]]);
                vregs[inst.dest] = @intCast(self.arrays.items[id].items.items.len);
            },
            .call_array_free => {
                const id = try self.checkArrayId(vregs[inst.args[0]]);
                self.arrays.items[id].items.clearAndFree(self.alloc);
                self.arrays.items[id].freed = true;
            },
            .call_map_new => {
                const flags = if (inst.arg_count >= 1) vregs[inst.args[0]] else 0;
                self.mem_lock.lockUncancelable(util.io());
                const id = self.maps.items.len;
                self.maps.append(self.alloc, .{ .str_keys = (flags & 1) != 0 }) catch {
                    self.mem_lock.unlock(util.io());
                    return error.OutOfMemory;
                };
                self.mem_lock.unlock(util.io());
                vregs[inst.dest] = MAP_TAG + id;
            },
            .call_map_set => {
                const id = try self.checkMapId(vregs[inst.args[0]]);
                var m = &self.maps.items[id];
                const k = vregs[inst.args[1]];
                const val = vregs[inst.args[2]];
                if (m.str_keys) {
                    const ks = try self.readLirString(k);
                    for (m.entries.items) |*e| {
                        if (e.occupied and std.mem.eql(u8, e.key_str, ks)) {
                            e.val = val;
                            return;
                        }
                    }
                    const dup = try self.alloc.dupe(u8, ks);
                    try m.entries.append(self.alloc, .{ .key_str = dup, .val = val, .occupied = true });
                } else {
                    for (m.entries.items) |*e| {
                        if (e.occupied and e.key_int == k) {
                            e.val = val;
                            return;
                        }
                    }
                    try m.entries.append(self.alloc, .{ .key_int = k, .val = val, .occupied = true });
                }
                m.count += 1;
            },
            .call_map_get => {
                const id = try self.checkMapId(vregs[inst.args[0]]);
                const m = &self.maps.items[id];
                const k = vregs[inst.args[1]];
                if (m.str_keys) {
                    const ks = try self.readLirString(k);
                    for (m.entries.items) |e| {
                        if (e.occupied and std.mem.eql(u8, e.key_str, ks)) {
                            vregs[inst.dest] = e.val;
                            return;
                        }
                    }
                } else {
                    for (m.entries.items) |e| {
                        if (e.occupied and e.key_int == k) {
                            vregs[inst.dest] = e.val;
                            return;
                        }
                    }
                }
                vregs[inst.dest] = 0;
            },
            .call_map_has => {
                const id = try self.checkMapId(vregs[inst.args[0]]);
                const m = &self.maps.items[id];
                const k = vregs[inst.args[1]];
                var found = false;
                if (m.str_keys) {
                    const ks = try self.readLirString(k);
                    for (m.entries.items) |e| {
                        if (e.occupied and std.mem.eql(u8, e.key_str, ks)) {
                            found = true;
                            break;
                        }
                    }
                } else {
                    for (m.entries.items) |e| {
                        if (e.occupied and e.key_int == k) {
                            found = true;
                            break;
                        }
                    }
                }
                vregs[inst.dest] = @intFromBool(found);
            },
            .call_map_del => {
                const id = try self.checkMapId(vregs[inst.args[0]]);
                var m = &self.maps.items[id];
                const k = vregs[inst.args[1]];
                var deleted = false;
                if (m.str_keys) {
                    const ks = try self.readLirString(k);
                    for (m.entries.items) |*e| {
                        if (e.occupied and std.mem.eql(u8, e.key_str, ks)) {
                            self.alloc.free(e.key_str);
                            e.key_str = &[_]u8{};
                            e.occupied = false;
                            m.count -= 1;
                            deleted = true;
                            break;
                        }
                    }
                } else {
                    for (m.entries.items) |*e| {
                        if (e.occupied and e.key_int == k) {
                            e.occupied = false;
                            m.count -= 1;
                            deleted = true;
                            break;
                        }
                    }
                }
                vregs[inst.dest] = @intFromBool(deleted);
            },
            .call_map_len => {
                const id = try self.checkMapId(vregs[inst.args[0]]);
                vregs[inst.dest] = @intCast(self.maps.items[id].count);
            },
            .call_map_free => {
                const id = try self.checkMapId(vregs[inst.args[0]]);
                for (self.maps.items[id].entries.items) |*e| {
                    if (e.occupied and e.key_str.len > 0) self.alloc.free(e.key_str);
                    e.occupied = false;
                }
                self.maps.items[id].entries.clearAndFree(self.alloc);
                self.maps.items[id].count = 0;
                self.maps.items[id].freed = true;
            },
            .call_chan_new => {
                const cap: usize = @intCast(@max(@as(i64, @bitCast(if (inst.arg_count >= 1) vregs[inst.args[0]] else 1)), 1));
                const ch = try self.alloc.create(VMChan);
                ch.* = .{ .cap = cap };
                self.mem_lock.lockUncancelable(util.io());
                const id = self.chans.items.len;
                self.chans.append(self.alloc, ch) catch {
                    self.mem_lock.unlock(util.io());
                    return error.OutOfMemory;
                };
                self.mem_lock.unlock(util.io());
                vregs[inst.dest] = CHAN_TAG + id;
            },
            .call_chan_send => {
                const id = try self.checkChanId(vregs[inst.args[0]]);
                const ch = self.chans.items[id];
                ch.mutex.lockUncancelable(util.io());
                defer ch.mutex.unlock(util.io());
                while (!ch.closed and ch.buf.items.len >= ch.cap) ch.not_full.wait(util.io(), &ch.mutex) catch {};
                if (!ch.closed) {
                    try ch.buf.append(self.alloc, vregs[inst.args[1]]);
                    ch.not_empty.signal(util.io());
                }
            },
            .call_chan_recv => {
                const id = try self.checkChanId(vregs[inst.args[0]]);
                const ch = self.chans.items[id];
                ch.mutex.lockUncancelable(util.io());
                defer ch.mutex.unlock(util.io());
                while (!ch.closed and ch.buf.items.len == 0) ch.not_empty.wait(util.io(), &ch.mutex) catch {};
                if (ch.buf.items.len == 0) {
                    vregs[inst.dest] = 0;
                } else {
                    const val = ch.buf.orderedRemove(0);
                    ch.not_full.signal(util.io());
                    vregs[inst.dest] = val;
                }
            },
            .call_chan_close => {
                const id = try self.checkChanId(vregs[inst.args[0]]);
                const ch = self.chans.items[id];
                ch.mutex.lockUncancelable(util.io());
                ch.closed = true;
                ch.not_empty.broadcast(util.io());
                ch.not_full.broadcast(util.io());
                ch.mutex.unlock(util.io());
            },
            .call_mutex_create => {
                const mx = try self.alloc.create(std.Io.Mutex);
                mx.* = .init;
                self.mem_lock.lockUncancelable(util.io());
                const id = self.mutexes.items.len;
                self.mutexes.append(self.alloc, mx) catch {
                    self.mem_lock.unlock(util.io());
                    return error.OutOfMemory;
                };
                self.mem_lock.unlock(util.io());
                vregs[inst.dest] = MUTEX_TAG + id;
            },
            .call_mutex_lock => {
                const id = try self.checkMutexId(vregs[inst.args[0]]);
                self.mutexes.items[id].lockUncancelable(util.io());
            },
            .call_mutex_unlock => {
                const id = try self.checkMutexId(vregs[inst.args[0]]);
                self.mutexes.items[id].unlock(util.io());
            },
            .call_thread_create => {
                const csrc = self.module.sourceFor(inst.fn_source_id, self.source);
                const fname = if (@as(usize, inst.fn_name_start) + @as(usize, inst.fn_name_len) <= csrc.len)
                    csrc[inst.fn_name_start..][0..inst.fn_name_len]
                else
                    return error.InvalidFunction;
                const fi = self.findFn(fname) orelse return error.InvalidFunction;
                const th = try self.alloc.create(VMThread);
                th.* = .{ .thread = undefined };
                const stack_data = self.alloc.alloc(u8, STACK_BYTES) catch {
                    self.alloc.destroy(th);
                    return error.OutOfMemory;
                };
                @memset(stack_data, 0);
                self.mem_lock.lockUncancelable(util.io());
                if (self.next_stack_slot >= STACK_SLOT_COUNT) {
                    self.mem_lock.unlock(util.io());
                    self.alloc.free(stack_data);
                    self.alloc.destroy(th);
                    return error.OutOfMemory;
                }
                const slot_offset = std.math.mul(u64, @intCast(self.next_stack_slot), @as(u64, STACK_BYTES)) catch {
                    self.mem_lock.unlock(util.io());
                    self.alloc.free(stack_data);
                    self.alloc.destroy(th);
                    return error.OutOfMemory;
                };
                const stack_base = std.math.add(u64, STACK_BASE, slot_offset) catch {
                    self.mem_lock.unlock(util.io());
                    self.alloc.free(stack_data);
                    self.alloc.destroy(th);
                    return error.OutOfMemory;
                };
                const id = self.threads.items.len;
                th.stack = .{ .base_addr = stack_base, .data = stack_data };
                self.threads.append(self.alloc, th) catch {
                    self.mem_lock.unlock(util.io());
                    self.alloc.free(stack_data);
                    self.alloc.destroy(th);
                    return error.OutOfMemory;
                };
                self.next_stack_slot += 1;
                self.mem_lock.unlock(util.io());
                th.thread = std.Thread.spawn(.{}, VMState.execThreadEntry, .{ self, fi, vregs[inst.args[1]], th }) catch {
                    self.mem_lock.lockUncancelable(util.io());
                    th.stack.active = false;
                    self.mem_lock.unlock(util.io());
                    th.join_mutex.lockUncancelable(util.io());
                    th.joined = true;
                    th.join_mutex.unlock(util.io());
                    return error.Trap;
                };
                vregs[inst.dest] = @intCast(id + 1);
            },
            .call_thread_join => {
                const tid = vregs[inst.args[0]];
                self.mem_lock.lockUncancelable(util.io());
                if (tid == 0 or tid > self.threads.items.len) {
                    self.mem_lock.unlock(util.io());
                    return error.Trap;
                }
                const th = self.threads.items[@intCast(tid - 1)];
                self.mem_lock.unlock(util.io());
                th.join_mutex.lockUncancelable(util.io());
                if (!th.joined) {
                    th.thread.join();
                    th.joined = true;
                }
                th.join_mutex.unlock(util.io());
                vregs[inst.dest] = @bitCast(th.exit_val);
            },
            .call_argc => vregs[inst.dest] = @intCast(self.prog_args.len),
            .call_argv => {
                const idx_i: i64 = @bitCast(vregs[inst.args[0]]);
                if (idx_i < 0 or @as(usize, @intCast(idx_i)) >= self.prog_args.len) return error.Trap;
                vregs[inst.dest] = try self.allocLirString(self.prog_args[@intCast(idx_i)]);
            },
            .call_getenv => {
                const key = try self.readLirString(vregs[inst.args[0]]);
                if (key.len == 0) {
                    vregs[inst.dest] = try self.allocLirString("");
                } else if (util.getEnv(key)) |val| {
                    vregs[inst.dest] = try self.allocLirString(val);
                } else {
                    vregs[inst.dest] = try self.allocLirString("");
                }
            },
            .call_sleep_ms => {
                const ms: i64 = @bitCast(vregs[inst.args[0]]);
                if (ms > 0) std.Io.sleep(util.io(), .fromMilliseconds(ms), .awake) catch {};
                if (inst.dest != 0) vregs[inst.dest] = 0;
            },
            .call_time_ns => {
                const diff: i128 = (std.Io.Clock.now(.awake, util.io()).nanoseconds) - self.start_ns;
                vregs[inst.dest] = @intCast(@max(diff, 0));
            },
            .call_work_item_id => {
                if (inst.dest != 0) vregs[inst.dest] = 0;
            },
            .call_local_id => {
                if (inst.dest != 0) vregs[inst.dest] = 0;
            },
            .call_group_id => {
                if (inst.dest != 0) vregs[inst.dest] = 0;
            },
            .call_barrier => {
                if (inst.dest != 0) vregs[inst.dest] = 0;
            },
            .call_getpid => vregs[inst.dest] = util.sysGetPid(),
            .call_getppid => vregs[inst.dest] = 1,
            .call_getuid => vregs[inst.dest] = if (comptime builtin.os.tag == .linux)
                @intCast(std.os.linux.getuid())
            else if (comptime builtin.link_libc and builtin.os.tag != .windows and builtin.os.tag != .wasi)
                @intCast(std.c.getuid())
            else
                1000,
            .call_term_size => {
                var row: u16 = 24;
                var col: u16 = 80;
                if (comptime builtin.os.tag == .linux) {
                    var w: std.posix.winsize = std.mem.zeroes(std.posix.winsize);
                    if (comptime @hasField(std.posix.winsize, "row")) {
                        w.row = 24;
                        w.col = 80;
                    } else {
                        w.ws_row = 24;
                        w.ws_col = 80;
                    }
                    _ = std.os.linux.ioctl(0, 0x5413, @intFromPtr(&w));
                    if (comptime @hasField(std.posix.winsize, "row")) {
                        row = w.row;
                        col = w.col;
                    } else {
                        row = w.ws_row;
                        col = w.ws_col;
                    }
                }
                vregs[inst.dest] = (@as(u64, row) << 16) | @as(u64, col);
            },
            .call_set_raw_mode => {
                const v = vregs[inst.args[0]];
                if (comptime builtin.os.tag == .linux) {
                    var termios: std.os.linux.termios = undefined;
                    if (std.os.linux.ioctl(0, 0x5401, @intFromPtr(&termios)) == 0) {
                        if (v != 0) {
                            termios.lflag.ECHO = false;
                            termios.lflag.ICANON = false;
                        } else {
                            termios.lflag.ECHO = true;
                            termios.lflag.ICANON = true;
                        }
                        _ = std.os.linux.ioctl(0, 0x5402, @intFromPtr(&termios));
                    }
                }
            },
            .call_read_key => {
                var buf: [1]u8 = undefined;
                const n = std.posix.read(0, &buf) catch 0;
                vregs[inst.dest] = @bitCast(if (n > 0) @as(i64, buf[0]) else @as(i64, -1));
            },
            .call_unlink => {
                const p = try self.readCString(vregs[inst.args[0]]);
                std.Io.Dir.cwd().deleteFile(util.io(), p) catch {
                    vregs[inst.dest] = @bitCast(@as(i64, -2));
                    return;
                };
                vregs[inst.dest] = 0;
            },
            .call_mkdir => {
                const p = try self.readCString(vregs[inst.args[0]]);
                if (std.fs.path.isAbsolute(p)) {
                    std.Io.Dir.createDirAbsolute(util.io(), p, .default_dir) catch |err| switch (err) {
                        error.PathAlreadyExists => {},
                        else => {
                            vregs[inst.dest] = @bitCast(@as(i64, -1));
                            return;
                        },
                    };
                } else {
                    std.Io.Dir.cwd().createDirPath(util.io(), p) catch {
                        vregs[inst.dest] = @bitCast(@as(i64, -1));
                        return;
                    };
                }
                vregs[inst.dest] = 0;
            },
            .call_open => {
                const p = try self.readCString(vregs[inst.args[0]]);
                const flags = vregs[inst.args[1]];
                const acc = flags & 3;
                const O_CREAT = 0x40;
                const O_TRUNC = 0x200;
                const O_APPEND = 0x400;
                const file_res = if ((flags & O_CREAT) != 0) blk_open: {
                    const f = std.Io.Dir.cwd().createFile(util.io(), p, .{ .read = (acc == 2), .truncate = (flags & O_TRUNC) != 0 }) catch {
                        vregs[inst.dest] = @bitCast(@as(i64, -2));
                        return;
                    };
                    if ((flags & O_APPEND) != 0) {
                        if (f.stat(util.io())) |st| {
                            fileSeekTo(f, st.size) catch {};
                        } else |_| {}
                    }
                    break :blk_open f;
                } else std.Io.Dir.cwd().openFile(util.io(), p, .{}) catch {
                    vregs[inst.dest] = @bitCast(@as(i64, -2));
                    return;
                };
                self.mem_lock.lockUncancelable(util.io());
                const fd = self.files.items.len;
                var start_pos: u64 = 0;
                if ((flags & O_APPEND) != 0) {
                    if (file_res.stat(util.io())) |st| start_pos = st.size else |_| {}
                }
                self.file_pos.append(self.alloc, start_pos) catch {
                    self.files.append(self.alloc, null) catch {};
                    vregs[inst.dest] = @bitCast(@as(i64, -1));
                    return;
                };
                self.files.append(self.alloc, file_res) catch {
                    self.mem_lock.unlock(util.io());
                    file_res.close(util.io());
                    return error.OutOfMemory;
                };
                self.mem_lock.unlock(util.io());
                vregs[inst.dest] = @intCast(fd);
            },
            .call_read => {
                const fd_i: i64 = @bitCast(vregs[inst.args[0]]);
                const n_i: i64 = @bitCast(vregs[inst.args[2]]);
                if (n_i < 0) return error.Trap;
                var empty_buf: [0]u8 = .{};
                const dst: []u8 = if (n_i > 0) try self.resolveSlice(vregs[inst.args[1]], @intCast(n_i), true) else &empty_buf;
                if (fd_i < 0 or @as(usize, @intCast(fd_i)) >= self.files.items.len) {
                    vregs[inst.dest] = @bitCast(@as(i64, -9));
                    return;
                }
                if (n_i == 0) {
                    vregs[inst.dest] = 0;
                    return;
                }
                if (fd_i == 0) {
                    const n = std.Io.File.stdin().readStreaming(util.io(), &.{dst}) catch {
                        vregs[inst.dest] = @bitCast(@as(i64, -5));
                        return;
                    };
                    vregs[inst.dest] = @intCast(n);
                } else if (self.files.items[@intCast(fd_i)]) |f| {
                    const n = f.readStreaming(util.io(), &.{dst}) catch {
                        vregs[inst.dest] = @bitCast(@as(i64, -5));
                        return;
                    };
                    self.file_pos.items[@intCast(fd_i)] +%= n;
                    vregs[inst.dest] = @intCast(n);
                } else {
                    vregs[inst.dest] = @bitCast(@as(i64, -9));
                }
            },
            .call_write => {
                const fd_i: i64 = @bitCast(vregs[inst.args[0]]);
                const n_i: i64 = @bitCast(vregs[inst.args[2]]);
                if (n_i < 0) return error.Trap;
                const src_s = if (n_i > 0) try self.resolveSlice(vregs[inst.args[1]], @intCast(n_i), false) else "";
                if (fd_i < 0) {
                    vregs[inst.dest] = @bitCast(@as(i64, -9));
                    return;
                }
                if (fd_i == 1) {
                    self.writeOut(src_s);
                    vregs[inst.dest] = @intCast(src_s.len);
                } else if (fd_i == 2) {
                    self.writeErr(src_s);
                    vregs[inst.dest] = @intCast(src_s.len);
                } else if (@as(usize, @intCast(fd_i)) < self.files.items.len and self.files.items[@intCast(fd_i)] != null) {
                    const f = self.files.items[@intCast(fd_i)].?;
                    f.writeStreamingAll(util.io(), src_s) catch {
                        vregs[inst.dest] = @bitCast(@as(i64, -5));
                        return;
                    };
                    self.file_pos.items[@intCast(fd_i)] +%= src_s.len;
                    vregs[inst.dest] = @intCast(src_s.len);
                } else {
                    vregs[inst.dest] = @bitCast(@as(i64, -9));
                }
            },
            .call_pread => {
                const fd_i: i64 = @bitCast(vregs[inst.args[0]]);
                const n_i: i64 = @bitCast(vregs[inst.args[2]]);
                const off_i: i64 = @bitCast(vregs[inst.args[3]]);
                if (n_i < 0 or off_i < 0) return error.Trap;
                if (fd_i < 0 or @as(usize, @intCast(fd_i)) >= self.files.items.len or self.files.items[@intCast(fd_i)] == null) {
                    vregs[inst.dest] = @bitCast(@as(i64, -9)); // -EBADF (fd 0/1/2 are non-seekable pipes)
                    return;
                }
                if (n_i == 0) {
                    vregs[inst.dest] = 0;
                    return;
                }
                const dst = try self.resolveSlice(vregs[inst.args[1]], @intCast(n_i), true);
                const f = self.files.items[@intCast(fd_i)].?;
                const n = f.readPositionalAll(util.io(), dst, @intCast(off_i)) catch {
                    vregs[inst.dest] = @bitCast(@as(i64, -5)); // -EIO
                    return;
                };
                vregs[inst.dest] = @intCast(n);
            },
            .call_pwrite => {
                const fd_i: i64 = @bitCast(vregs[inst.args[0]]);
                const n_i: i64 = @bitCast(vregs[inst.args[2]]);
                const off_i: i64 = @bitCast(vregs[inst.args[3]]);
                if (n_i < 0 or off_i < 0) return error.Trap;
                if (fd_i < 0 or @as(usize, @intCast(fd_i)) >= self.files.items.len or self.files.items[@intCast(fd_i)] == null) {
                    vregs[inst.dest] = @bitCast(@as(i64, -9));
                    return;
                }
                if (n_i == 0) {
                    vregs[inst.dest] = 0;
                    return;
                }
                const src = try self.resolveSlice(vregs[inst.args[1]], @intCast(n_i), false);
                const f = self.files.items[@intCast(fd_i)].?;
                f.writePositionalAll(util.io(), src, @intCast(off_i)) catch {
                    vregs[inst.dest] = @bitCast(@as(i64, -5));
                    return;
                };
                vregs[inst.dest] = @intCast(src.len);
            },
            .call_lseek => {
                const fd_i: i64 = @bitCast(vregs[inst.args[0]]);
                const off_i: i64 = @bitCast(vregs[inst.args[1]]);
                const whence_i: i64 = @bitCast(vregs[inst.args[2]]);
                if (fd_i < 0 or @as(usize, @intCast(fd_i)) >= self.files.items.len or self.files.items[@intCast(fd_i)] == null) {
                    vregs[inst.dest] = @bitCast(@as(i64, -9));
                    return;
                }
                const f = self.files.items[@intCast(fd_i)].?;
                if (whence_i == 0) { // SEEK_SET
                    if (off_i < 0) return error.Trap;
                    fileSeekTo(f, @intCast(off_i)) catch {
                        vregs[inst.dest] = @bitCast(@as(i64, -22));
                        return;
                    };
                    self.file_pos.items[@intCast(fd_i)] = @intCast(off_i);
                } else if (whence_i == 1) { // SEEK_CUR
                    fileSeekBy(f, off_i) catch {
                        vregs[inst.dest] = @bitCast(@as(i64, -22));
                        return;
                    };
                    const new_pos: i128 = @as(i128, self.file_pos.items[@intCast(fd_i)]) + off_i;
                    if (new_pos < 0) {
                        vregs[inst.dest] = @bitCast(@as(i64, -22));
                        return;
                    }
                    self.file_pos.items[@intCast(fd_i)] = @intCast(new_pos);
                } else if (whence_i == 2) { // SEEK_END: position = size + off (POSIX)
                    const st = f.stat(util.io()) catch {
                        vregs[inst.dest] = @bitCast(@as(i64, -22));
                        return;
                    };
                    const new_pos: i128 = @as(i128, st.size) + off_i;
                    if (new_pos < 0) {
                        vregs[inst.dest] = @bitCast(@as(i64, -22));
                        return;
                    }
                    fileSeekTo(f, @intCast(new_pos)) catch {
                        vregs[inst.dest] = @bitCast(@as(i64, -22));
                        return;
                    };
                    self.file_pos.items[@intCast(fd_i)] = @intCast(new_pos);
                } else {
                    vregs[inst.dest] = @bitCast(@as(i64, -22)); // -EINVAL
                    return;
                }
                vregs[inst.dest] = self.file_pos.items[@intCast(fd_i)];
            },
            .call_close => {
                const fd_i: i64 = @bitCast(vregs[inst.args[0]]);
                if (fd_i >= 3 and @as(usize, @intCast(fd_i)) < self.files.items.len) {
                    if (self.files.items[@intCast(fd_i)]) |f| {
                        f.close(util.io());
                        self.files.items[@intCast(fd_i)] = null;
                        self.file_pos.items[@intCast(fd_i)] = 0;
                        vregs[inst.dest] = 0;
                        return;
                    }
                }
                vregs[inst.dest] = @bitCast(@as(i64, -9));
            },
            .call_stat => {
                const p = try self.readCString(vregs[inst.args[0]]);
                if (inst.arg_count >= 2) {
                    const buf = try self.resolveSlice(vregs[inst.args[1]], 144, true);
                    const st = std.Io.Dir.cwd().statFile(util.io(), p, .{}) catch {
                        vregs[inst.dest] = @bitCast(@as(i64, -2));
                        return;
                    };
                    @memset(buf, 0);
                    std.mem.writeInt(i64, buf[48..56], @intCast(st.size), .little);
                    vregs[inst.dest] = 0;
                } else {
                    const st = std.Io.Dir.cwd().statFile(util.io(), p, .{}) catch {
                        vregs[inst.dest] = @bitCast(@as(i64, -2));
                        return;
                    };
                    vregs[inst.dest] = @intCast(st.size);
                }
            },
            .call_tcp_socket, .call_tcp_listen, .call_tcp_accept, .call_tcp_connect, .call_sock_send, .call_sock_recv, .call_syscall => {
                vregs[inst.dest] = @bitCast(@as(i64, -38)); // -ENOSYS in VM
            },
            else => return error.Trap,
        }
    }

    fn checkArrayId(self: *VMState, handle: u64) VMError!usize {
        if (handle < ARRAY_TAG or handle >= MAP_TAG) return error.MemoryFault;
        const id: usize = @intCast(handle - ARRAY_TAG);
        if (id >= self.arrays.items.len or self.arrays.items[id].freed) return error.MemoryFault;
        return id;
    }

    fn checkMapId(self: *VMState, handle: u64) VMError!usize {
        if (handle < MAP_TAG or handle >= CHAN_TAG) return error.MemoryFault;
        const id: usize = @intCast(handle - MAP_TAG);
        if (id >= self.maps.items.len or self.maps.items[id].freed) return error.MemoryFault;
        return id;
    }

    fn checkChanId(self: *VMState, handle: u64) VMError!usize {
        if (handle < CHAN_TAG or handle >= MUTEX_TAG) return error.MemoryFault;
        const id: usize = @intCast(handle - CHAN_TAG);
        if (id >= self.chans.items.len) return error.MemoryFault;
        return id;
    }

    fn checkMutexId(self: *VMState, handle: u64) VMError!usize {
        if (handle < MUTEX_TAG or handle >= FN_TAG) return error.MemoryFault;
        const id: usize = @intCast(handle - MUTEX_TAG);
        if (id >= self.mutexes.items.len) return error.MemoryFault;
        return id;
    }
};

fn formatLirFloat(buf: []u8, bits: u64) []const u8 {
    const x: f64 = @bitCast(bits);
    if (std.math.isNan(x)) return "nan";
    var pos: usize = 0;
    if ((bits >> 63) != 0) {
        buf[pos] = '-';
        pos += 1;
    }
    var ax = @abs(x);
    if (std.math.isInf(ax)) {
        @memcpy(buf[pos..][0..3], "inf");
        return buf[0 .. pos + 3];
    }
    if (ax == 0.0) {
        @memcpy(buf[pos..][0..3], "0.0");
        return buf[0 .. pos + 3];
    }
    var use_sci = false;
    var exp10: i32 = 0;
    if (ax >= 1.0e15) {
        use_sci = true;
        while (ax >= 10.0) {
            ax *= 0.1;
            exp10 += 1;
        }
    } else if (ax < 1.0e-4) {
        use_sci = true;
        var it: usize = 0;
        while (it < 350 and ax < 1.0) : (it += 1) {
            ax *= 10.0;
            exp10 -= 1;
        }
    }
    var ip: i64 = @intFromFloat(ax);
    var fp: i64 = @intFromFloat((ax - @as(f64, @floatFromInt(ip))) * 1_000_000.0 + 0.5);
    if (fp >= 1_000_000) {
        fp -= 1_000_000;
        ip += 1;
    }
    const ip_s = std.fmt.bufPrint(buf[pos..], "{d}.", .{ip}) catch return "0.0";
    pos += ip_s.len;
    var fbuf: [6]u8 = undefined;
    var k: usize = 6;
    while (k > 0) {
        k -= 1;
        fbuf[k] = @intCast('0' + @rem(fp, 10));
        fp = @divTrunc(fp, 10);
    }
    var flen: usize = 6;
    while (flen > 1 and fbuf[flen - 1] == '0') flen -= 1;
    @memcpy(buf[pos..][0..flen], fbuf[0..flen]);
    pos += flen;
    if (use_sci) {
        const sign_ch: u8 = if (exp10 >= 0) '+' else '-';
        const ae: u32 = @intCast(if (exp10 >= 0) exp10 else -exp10);
        const es = std.fmt.bufPrint(buf[pos..], "e{c}{d}", .{ sign_ch, ae }) catch return buf[0..pos];
        pos += es.len;
    }
    return buf[0..pos];
}

pub fn execute(
    alloc: std.mem.Allocator,
    module: *const IRModule,
    source: []const u8,
    prog_args: []const []const u8,
    capture_io: bool,
    opts: ExecOptions,
) !VMResult {
    const vm = try VMState.init(alloc, module, source);
    defer vm.deinit();
    vm.prog_args = prog_args;
    vm.capture_io = capture_io;
    vm.max_steps = opts.max_steps;
    vm.max_wall_ms = opts.max_wall_ms;
    var result = VMResult{};
    if (vm.run()) |code| {
        result.exit_code = code;
    } else |err| {
        result.trapped = true;
        result.exit_code = switch (err) {
            error.Trap, error.MemoryFault, error.StackOverflow => 132,
            // 124: the conventional "timed out" exit code (cf. timeout(1)).
            error.StepLimitExceeded, error.WallTimeExceeded => 124,
            else => 1,
        };
        result.trap_kind = switch (err) {
            error.Trap => .trap,
            error.MemoryFault => .memory_fault,
            error.StackOverflow => .stack_overflow,
            error.StepLimitExceeded => .step_limit,
            error.WallTimeExceeded => .wall_time,
            else => .other,
        };
    }
    result.steps = vm.steps;
    if (capture_io) {
        result.stdout = try vm.out_buf.toOwnedSlice(alloc);
        result.stderr = try vm.err_buf.toOwnedSlice(alloc);
    }
    return result;
}
