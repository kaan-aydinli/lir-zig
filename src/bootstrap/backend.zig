// ════════════════════════════════════════════════════════════════════════════
// BACKEND ABSTRACTION & TARGET DISPATCH
// Routes verified IRModule + Target to the requested or auto-selected backend:
//   - native_elf  : Direct zero-dependency x86-64 Linux ELF64 machine code
//   - native_wasm : Direct zero-dependency wasm32-wasi .wasm binary emitter
//   - c           : Portable C11 emitter + host/cross C toolchain (ELF/Mach-O/PE/WASM)
//   - vm          : Portable in-process IR Virtual Machine (any host CPU/OS)
// ════════════════════════════════════════════════════════════════════════════

const std = @import("std");
const ir = @import("kor/ir.zig");
const target_mod = @import("target.zig");
const ir_codegen_mod = @import("kor/native.zig");
const c_backend_mod = @import("kor/bridge.zig");
const wasm_backend_mod = @import("wasm_backend.zig");
const ir_vm_mod = @import("kor/vm.zig");
const nvptx_mod = @import("kor/nvptx.zig");

pub const Target = target_mod.Target;
pub const BackendKind = target_mod.BackendKind;
pub const VMResult = ir_vm_mod.VMResult;

pub const BackendError = error{
    UnsupportedTarget,
    UnsupportedTargetForNativeElf,
    UnsupportedTargetForNativeWasm,
    InvalidBackendForBuild,
    UndefinedFunctionCall,
    CodeTooLarge,
    InvalidELFSize,
    MissingMain,
    InvalidFunction,
    CCompilerNotFound,
    CrossCompilerNotFound,
    CCompileFailed,
    /// A called `extern "C"` function on a backend with no linker to
    /// resolve it against (native ELF, Wasm). The C11 backend links it.
    UnsupportedExtern,
    /// An extern signature the C11 bridge cannot represent in C.
    UnsupportedExternSig,
    /// `@wgmma_m64n32k16_f32_f16` outside the NVPTX backend.
    UnsupportedWgmma,
    /// Hopper cluster / DSMEM builtins outside the NVPTX backend.
    UnsupportedDsemem,
    /// IR the NVPTX emitter's documented subset cannot lower.
    UnsupportedNvptx,
    /// A function needs more virtual registers than the native backend's
    /// fixed tables hold; truncating them would silently miscompile.
    TooManyVregs,
    OutOfMemory,
};

fn moduleUsesWgmma(module: *const ir.IRModule) bool {
    for (module.fns[0..module.fn_count]) |*f| {
        for (f.blocks[0..f.block_count]) |*b| {
            for (b.insts[0..b.inst_count]) |inst| {
                if (inst.op == .call_wgmma_mma) return true;
            }
        }
    }
    return false;
}

fn moduleExceedsNativeVregs(module: *const ir.IRModule) bool {
    for (module.fns[0..module.fn_count]) |*f| {
        if (@as(usize, f.vreg_count) + 2 > ir_codegen_mod.MAX_VREGS) return true;
    }
    return false;
}

fn moduleUsesDsemem(module: *const ir.IRModule) bool {
    for (module.fns[0..module.fn_count]) |*f| {
        for (f.blocks[0..f.block_count]) |*b| {
            for (b.insts[0..b.inst_count]) |inst| {
                switch (inst.op) {
                    .call_cluster_sync, .call_dsmem_map, .call_dsmem_store_f32, .call_dsmem_load_f32 => return true,
                    else => {},
                }
            }
        }
    }
    return false;
}

/// True when any call (direct or via a taken fn address) targets a body-less
/// extern declaration. Declaring an extern fn and never calling it is fine
/// on every backend; calling one needs a linker (C11) or a PTX extern decl.
fn moduleCallsExtern(module: *const ir.IRModule) bool {
    for (module.fns[0..module.fn_count]) |*f| {
        for (f.blocks[0..f.block_count]) |*b| {
            for (b.insts[0..b.inst_count]) |inst| {
                const callee: ?i32 = switch (inst.op) {
                    .call => blk: {
                        if (inst.callee_fn_idx >= 0) break :blk inst.callee_fn_idx;
                        const csrc = module.sourceFor(inst.fn_source_id, "");
                        if (inst.fn_name_start > csrc.len or inst.fn_name_len > csrc.len - inst.fn_name_start) break :blk null;
                        const cname = csrc[inst.fn_name_start..][0..inst.fn_name_len];
                        var found: ?i32 = null;
                        for (module.fns[0..module.fn_count], 0..) |*cf, ci| {
                            const cfsrc = module.sourceFor(cf.source_id, "");
                            if (cf.name_start > cfsrc.len or cf.name_len > cfsrc.len - cf.name_start) continue;
                            if (std.mem.eql(u8, cfsrc[cf.name_start..][0..cf.name_len], cname)) {
                                found = @intCast(ci);
                                break;
                            }
                        }
                        break :blk found;
                    },
                    .fn_addr => inst.callee_fn_idx,
                    else => null,
                };
                if (callee) |ci| {
                    if (ci >= 0 and @as(u32, @intCast(ci)) < module.fn_count and module.fns[@intCast(ci)].accel.is_extern) return true;
                }
            }
        }
    }
    return false;
}

pub fn emitCSource(
    alloc: std.mem.Allocator,
    module: *const ir.IRModule,
    source: []const u8,
    target: Target,
) ![]u8 {
    if (!target.isSupported()) return error.UnsupportedTarget;
    if (target.arch == .nvptx) return error.UnsupportedTarget;
    if (moduleUsesWgmma(module)) return error.UnsupportedWgmma;
    if (moduleUsesDsemem(module)) return error.UnsupportedDsemem;
    return try c_backend_mod.emitC(alloc, module, source, target);
}

/// Which instruction set the native backend may assume.
///
/// `.host` samples CPUID on the machine doing the compile and uses whatever it
/// reports, pairing every such instruction with a fail-closed startup check so
/// the artifact can never meet a CPU that lacks it silently. `.baseline` keeps
/// the portable x86-64 forms (software popcount) for artifacts that will be
/// copied to machines the compiler never saw.
pub const CpuMode = enum { host, baseline };

pub fn emitBinary(
    alloc: std.mem.Allocator,
    module: *const ir.IRModule,
    source: []const u8,
    target: Target,
    requested_backend: BackendKind,
    cpu_mode: CpuMode,
) ![]u8 {
    if (!target.isSupported()) return error.UnsupportedTarget;
    const kind = target.resolveBackend(requested_backend);
    if (target.arch == .nvptx) {
        if (kind != .nvptx) return error.UnsupportedTarget;
        return nvptx_mod.emitPtx(alloc, module, source);
    }
    if (kind != .nvptx and moduleUsesWgmma(module)) return error.UnsupportedWgmma;
    if (kind != .nvptx and moduleUsesDsemem(module)) return error.UnsupportedDsemem;
    switch (kind) {
        .nvptx => return error.UnsupportedTarget,
        .native_elf => {
            if (moduleCallsExtern(module)) return error.UnsupportedExtern;
            if (moduleExceedsNativeVregs(module)) return error.TooManyVregs;
            if (target.arch != .x86_64 or target.os != .linux) {
                return error.UnsupportedTargetForNativeElf;
            }
            const ir_cg = alloc.create(ir_codegen_mod.IRCodegen) catch return error.OutOfMemory;
            defer alloc.destroy(ir_cg);
            ir_cg.init(source, module);
            if (cpu_mode == .baseline) {
                ir_cg.cpu_popcnt = false;
                ir_cg.cpu_simd_dispatch = false;
            }
            ir_cg.compile();
            if (ir_cg.invalid_reference) return error.UndefinedFunctionCall;
            if (ir_cg.overflowed) return error.CodeTooLarge;

            const output_size = ir_cg.requiredOutputSize();
            const output = alloc.alloc(u8, output_size) catch return error.OutOfMemory;
            errdefer alloc.free(output);
            const size = ir_cg.generateELF(output);
            if (size != output.len) return error.InvalidELFSize;
            return output;
        },
        .native_wasm => {
            if (!target.isWasm32Wasi()) {
                return error.UnsupportedTargetForNativeWasm;
            }
            if (moduleCallsExtern(module)) return error.UnsupportedExtern;
            return try wasm_backend_mod.emitWasm(alloc, module, source);
        },
        .c => {
            return try c_backend_mod.compileToBinary(alloc, module, source, target);
        },
        .vm, .auto => return error.InvalidBackendForBuild,
    }
}

pub const VMExecOptions = ir_vm_mod.ExecOptions;
pub const DEFAULT_VM_MAX_STEPS = ir_vm_mod.DEFAULT_MAX_STEPS;
pub const DEFAULT_VM_MAX_WALL_MS = ir_vm_mod.DEFAULT_MAX_WALL_MS;

pub fn executeVM(
    alloc: std.mem.Allocator,
    module: *const ir.IRModule,
    source: []const u8,
    prog_args: []const []const u8,
    capture_io: bool,
    opts: VMExecOptions,
) !VMResult {
    return try ir_vm_mod.execute(alloc, module, source, prog_args, capture_io, opts);
}
