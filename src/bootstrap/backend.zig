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
    OutOfMemory,
};

pub fn emitCSource(
    alloc: std.mem.Allocator,
    module: *const ir.IRModule,
    source: []const u8,
    target: Target,
) ![]u8 {
    if (!target.isSupported()) return error.UnsupportedTarget;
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
    switch (kind) {
        .native_elf => {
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
