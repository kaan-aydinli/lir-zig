// LIR Compiler — Entry Point, Portable CLI, and Public API Exports
//
// Usage: lir build <file.lir> [-o output] [-O0|-O1|-O2] [--target <triple>] [--backend <kind>] [--fast-math] [--emit-ir] [--emit-c]
//        lir run <file.lir> [-O0|-O1|-O2] [--target <triple>] [--backend <kind>] [--fast-math] [-- args...]
//        lir check <file.lir> [--target <triple>]
//        lir ir <file.lir> [-O0|-O1|-O2] [--target <triple>]
//        lir test [file.lir] [-O0|-O1|-O2] [--target <triple>] [--backend <kind>]
//        lir targets
//        lir init [name]

const std = @import("std");
const builtin = @import("builtin");

const util = @import("util.zig");
const diag_mod = @import("diag.zig");
const lex = @import("lexer.zig");
const parser_mod = @import("parser.zig");
const sema_mod = @import("sema.zig");
const optimizer_mod = @import("kor/ast_opt.zig");
const ir_mod = @import("kor/ir.zig");
const ir_gen_mod = @import("ir_gen.zig");
const ir_opt_mod = @import("kor/opt.zig");
const ir_codegen_mod = @import("kor/native.zig");
const target_mod = @import("target.zig");
const backend_mod = @import("backend.zig");
const driver_mod = @import("driver.zig");
const c_backend_mod = @import("kor/bridge.zig");
const wasm_backend_mod = @import("wasm_backend.zig");
const ir_vm_mod = @import("kor/vm.zig");

// Re-export public types for tests and library callers
pub const TokenKind = lex.TokenKind;
pub const Token = lex.Token;
pub const Lexer = lex.Lexer;
pub const NodeKind = parser_mod.NodeKind;
pub const ASTNode = parser_mod.ASTNode;
pub const AST = parser_mod.AST;
pub const Parser = parser_mod.Parser;
pub const Sema = sema_mod.Sema;
pub const SemaInfo = sema_mod.SemaInfo;
pub const Optimizer = optimizer_mod.Optimizer;
pub const IRModule = ir_mod.IRModule;
pub const IRGen = ir_gen_mod.IRGen;
pub const OptLevel = ir_opt_mod.OptLevel;
pub const IRCodegen = ir_codegen_mod.IRCodegen;
pub const DiagList = diag_mod.DiagList;
pub const Target = target_mod.Target;
pub const Arch = target_mod.Arch;
pub const OS = target_mod.OS;
pub const BinaryFormat = target_mod.BinaryFormat;
pub const BackendKind = target_mod.BackendKind;
pub const Backend = backend_mod;
pub const Driver = driver_mod;
pub const Compiler = driver_mod.Compiler;
pub const CBackend = c_backend_mod;
pub const WasmBackend = wasm_backend_mod;
pub const IRVM = ir_vm_mod;
/// The second paradigm: programs as falsifiable fields rather than objects.
pub const CMF = cmf_mod;

/// Exposed for the language-catalogue conformance test: the builtin table is
/// the authority for which call names may resolve.
pub fn sema_lookupBuiltin(name: []const u8) ?sema_mod.BuiltinSpec {
    return sema_mod.lookupBuiltin(name);
}

const eql = util.eql;
const printStr = util.printStr;
const printErr = util.printErr;
const printUsize = util.printUsize;
const project = @import("project.zig");
const manifest = @import("manifest.zig");
const sysExit = util.sysExit;
const repl_mod = @import("repl.zig");
const langcmd_mod = @import("langcmd.zig");
const explain_mod = @import("explain.zig");
const langref_mod = @import("langref.zig");
const cmf_mod = @import("cmf.zig");

// ════════════════════════════════════════════════════════════════════════════
// CLI
// ════════════════════════════════════════════════════════════════════════════

/// Single source of truth for the compiler version string. `build.zig.zon`
/// carries the release version; this constant must match it (guarded by a test).
pub const version = "2.3.0";

pub fn main(init: std.process.Init) !void {
    const alloc = std.heap.page_allocator;
    util.setIo(init.io);
    util.setEnviron(init.environ_map);
    const args = std.process.Args.toSlice(init.minimal.args, alloc) catch {
        printErr("Error: unable to read process arguments\n");
        sysExit(1);
    };
    defer alloc.free(args);

    if (args.len < 2) {
        const stdin_tty = std.Io.File.stdin().isTty(init.io) catch false;
        if (stdin_tty) {
            repl_mod.cmdRepl();
            return;
        }
        printUsage();
        return;
    }

    const command = args[1];
    if (eql(command, "help") or eql(command, "--help") or eql(command, "-h")) {
        printUsage();
    } else if (eql(command, "version") or eql(command, "--version") or eql(command, "-V")) {
        printStr("lir " ++ version ++ " (ZigLIR compiler; implemented in Zig)\n");
    } else if (eql(command, "targets")) {
        printTargets();
    } else if (eql(command, "lang")) {
        langcmd_mod.cmdLang(args[2..]);
    } else if (eql(command, "cmf")) {
        cmf_mod.cmdCmf(args[2..]);
    } else if (eql(command, "builtins") or eql(command, "builtin")) {
        langcmd_mod.cmdBuiltins(args[2..]);
    } else if (eql(command, "build")) {
        cmdBuild(args[2..]);
    } else if (eql(command, "run")) {
        cmdRun(args[2..]);
    } else if (eql(command, "check")) {
        cmdCheck(args[2..]);
    } else if (eql(command, "ir")) {
        cmdIr(args[2..]);
    } else if (eql(command, "ast")) {
        cmdAst(args[2..]);
    } else if (eql(command, "explain")) {
        cmdExplain(args[2..]);
    } else if (eql(command, "test")) {
        cmdTest(args[2..]);
    } else if (eql(command, "init")) {
        var positional: ?[]const u8 = null;
        var for_agents = false;
        for (args[2..]) |arg| {
            if (eql(arg, "--ai") or eql(arg, "--agent") or eql(arg, "--agents")) {
                for_agents = true;
            } else if (eql(arg, "--help") or eql(arg, "-h")) {
                printStr("Usage: lir init [name] [--ai]\n\nCreates <name>/project.manifest, src/main.lir, src/lib.lir,\nsrc/tests.lir and .gitignore. --ai also writes AGENTS.md and lir.agent.json\n(orientation guide and machine-readable capability manifest). Never\noverwrites an existing directory.\n");
                return;
            } else if (arg.len > 0 and arg[0] == '-') {
                unexpectedArgument(arg);
            } else if (positional == null) {
                positional = arg;
            } else {
                unexpectedArgument(arg);
            }
        }
        const name = positional orelse "myproject";
        cmdInit(name, for_agents);
    } else if (eql(command, "repl")) {
        repl_mod.cmdRepl();
    } else if (eql(command, "install")) {
        cmdInstall();
    } else {
        const known_commands = [_][]const u8{
            "build", "run", "check", "ir", "ast", "explain", "test", "targets", "lang", "builtins", "init", "repl", "install", "help", "version",
        };
        printErr("Unknown command: '");
        printErr(command);
        printErr("'.");
        if (util.findSimilarName(command, &known_commands, 2)) |sugg| {
            printErr(" Did you mean 'lir ");
            printErr(sugg);
            printErr("'?");
        }
        printErr("\nRun 'lir help' for usage.\n");
        sysExit(1);
    }
}

fn printJsonEscaped(text: []const u8) void {
    printStr("\"");
    for (text) |ch| {
        switch (ch) {
            '"' => printStr("\\\""),
            '\\' => printStr("\\\\"),
            '\n' => printStr("\\n"),
            '\r' => printStr("\\r"),
            '\t' => printStr("\\t"),
            else => {
                if (ch < 0x20) {
                    var buf: [8]u8 = undefined;
                    const esc = std.fmt.bufPrint(&buf, "\\u{x:0>4}", .{ch}) catch "";
                    printStr(esc);
                } else {
                    var one = [_]u8{ch};
                    printStr(one[0..]);
                }
            },
        }
    }
    printStr("\"");
}

/// Actionable hint for failures that are about the environment rather than the
/// program. Printed after the error name so a user (or an agent) knows what to
/// change instead of seeing a bare enum value.
fn printErrorHint(err: anyerror) void {
    switch (err) {
        error.CrossCompilerNotFound => printErr(
            "  hint: cross-compiling to a non-host target through the C11 backend needs 'zig' on PATH (or CC set to a cross-compiler);\n" ++
                "        run 'lir build <file> --emit-c' to emit portable C11 and compile it wherever you like,\n" ++
                "        or 'lir run <file> --backend=vm' to execute the program here.\n",
        ),
        error.CCompilerNotFound => printErr(
            "  hint: the C11 backend needs a C compiler; install one (cc/clang/gcc) or put 'zig' on PATH.\n" ++
                "        The native ELF backend (default for x86_64-linux) and --backend=vm need no external toolchain.\n",
        ),
        error.CCompileFailed => printErr(
            "  hint: the host C compiler rejected the generated C11. Re-run with 'lir build <file> --emit-c -o out.c' to inspect it.\n",
        ),
        error.UnsupportedTarget, error.UnsupportedTargetForNativeElf, error.UnsupportedTargetForNativeWasm => printErr(
            "  hint: run 'lir targets' for the supported triples and the backend that serves each one.\n",
        ),
        error.Unsupported => printErr(
            "  hint: the program uses something the selected target cannot provide; try --backend=vm to run it here.\n",
        ),
        error.UnsupportedExtern => printErr(
            "  hint: a called extern \"C\" function needs a linker; build with --backend=c (the C11 backend emits the declaration and links it) or --emit-c.\n",
        ),
        error.UnsupportedExternSig => printErr(
            "  hint: this extern signature cannot be represented in C (aggregate/function types are unsupported); keep extern params scalar, pointers, strings (data pointer only), f32/f64, or void.\n",
        ),
        error.UnsupportedWgmma => printErr(
            "  hint: @wgmma_m64n32k16_f32_f16 exists only in PTX; build with --target=nvptx-sm90a --backend=nvptx (build-only output, run it on a GPU host).\n",
        ),
        error.UnsupportedNvptx => printErr(
            "  hint: this IR uses a construct outside the NVPTX subset (see kor/nvptx.zig); keep kernels to scalar f32/f64/i64 arithmetic, global pointer loads/stores, and non-kernel calls.\n",
        ),
        error.FastMathRequiresNativeO2 => printErr(
            "  hint: --fast-math currently requires -O2 on native x86-64 Linux with --cpu=host; it cannot be used with VM, C, WASM, or baseline CPU mode.\n",
        ),
        else => {},
    }
}

fn printUsage() void {
    printStr(
        \\LIR Compiler v2.3.0
        \\
        \\Usage: lir <command> [options]
        \\
        \\Commands:
        \\  build [file|dir]    Compile LIR source to native or cross-platform binary
        \\    -o <path>           Output binary (or C file when --emit-c is passed)
        \\    -O0 | -O1 | -O2     Optimization level (default: -O2)
        \\    --target <triple>   Target platform (run 'lir targets' for list)
        \\    --backend <kind>    Backend: auto | native | wasm | c | vm | nvptx
        \\    --cpu <mode>        host (default): CPU-specific paths are guarded or
        \\                        selected at runtime, including the AVX-512_VNNI
        \\                        blob behind @vnni_dot_u8_i8 (scalar fallback);
        \\                        avx512vnni: same runtime dispatch, requested
        \\                        explicitly; baseline: portable x86-64
        \\                        (software popcount and SSE2 vector operations)
        \\    --fast-math        Native x86-64 Linux O2, --cpu=host only: permit
        \\                        FMA/reassociated dot sums (not bit-identical)
        \\    --emit-ir           Print lowered & optimized IR to stdout
        \\    --emit-c            Emit standalone portable C11 source instead of linking
        \\    --emit-cl           Emit OpenCL C for @kernel functions (Intel GPU path:
        \\                        then `clang -x cl -cl-std=CL2.0 -target spirv64`)
        \\  run [file|dir]      Compile and execute (supports --backend=vm/wasm/c/native)
        \\    --fast-math        Same native-only arithmetic mode as build
        \\  check [file|dir]    Type-check, verify IR, and report diagnostics only
        \\  ir [file|dir]       Dump lowered & optimized IR
        \\  ast [file|dir]      Pretty-print the Abstract Syntax Tree
        \\  test [file|dir]     Run the #[test] suite
        \\  lang [feature]      Language catalogue: what LIR accepts (--json/--markdown)
        \\  builtins [name]     Builtin catalogue with signatures (--json)
        \\  cmf <file.cmf>      Check a Causal Morphogenetic Field header (claims, not classes)
        \\  explain [topic]     Knowledge base; also accepts diagnostics codes (LIR-E3004)
        \\  targets             List supported cross-compilation targets and host defaults
        \\  init [name]         Create a new project (--ai adds AGENTS.md + agent manifest)
        \\  repl                Start interactive Read-Eval-Print Loop
        \\  install             Install lir binary to system PATH
        \\  help                Show this help
        \\  version             Show version
        \\
        \\Diagnostics options (any command):
        \\  --diagnostics=human Error snippets with caret and help (default)
        \\  --diagnostics=short One machine-friendly line per diagnostic
        \\  --json              JSON result on stdout, JSON diagnostics on stderr
        \\
        \\With no file/dir, commands load ./project.manifest.
        \\
        \\Examples:
        \\  lir build main.lir -O2 -o main
        \\  lir run main.lir --backend=vm -- arg1 arg2
        \\  lir check main.lir --json
        \\  lir lang --json > lang.json
        \\  lir builtins --group=string
        \\  lir explain ai
        \\  lir build main.lir --target=wasm32-wasi -o main.wasm
        \\  lir build main.lir --target=aarch64-macos -o main_mac
        \\  lir build main.lir --emit-c -o main.c
        \\
    );
}

fn printTargets() void {
    const host = Target.host();
    var buf: [64]u8 = undefined;
    printStr("Host target: ");
    printStr(host.triple(&buf));
    printStr(" (default backend: ");
    printStr(host.resolveBackend(.auto).name());
    printStr(")\n\nSupported targets:\n");
    printStr("  x86_64-linux      ELF64 (native-elf or c11)\n");
    printStr("  aarch64-linux     ELF64 (c11)\n");
    printStr("  riscv64-linux     ELF64 (c11)\n");
    printStr("  aarch64-macos     Mach-O (c11)\n");
    printStr("  x86_64-macos      Mach-O (c11)\n");
    printStr("  x86_64-windows    PE/COFF .exe (c11)\n");
    printStr("  aarch64-windows   PE/COFF .exe (c11)\n");
    printStr("  wasm32-wasi       WebAssembly .wasm (native-wasm or c11)\n");
    printStr("  x86_64-freebsd    ELF64 (c11)\n");
    printStr("  aarch64-freebsd   ELF64 (c11)\n");
    printStr("  nvptx-sm90a       PTX (nvptx; build-only — compile the .ptx with ptxas on a GPU host)\n");
    printStr("\nBackends:\n");
    printStr("  auto              native-elf (x86_64-linux), native-wasm (wasm32-wasi), nvptx (nvptx-sm90a), c11 (others)\n");
    printStr("  native | elf      Zero-dependency x86-64 ELF64 machine code backend\n");
    printStr("  wasm              Zero-dependency wasm32-wasi .wasm binary emitter\n");
    printStr("  c | c11           Portable C11 emitter + zig cc / CC cross-compiler\n");
    printStr("  vm                Portable in-process IR VM (runs any program on any host)\n");
    printStr("  nvptx | ptx       PTX emitter for --target=nvptx-sm90a (build-only, never executed here)\n");
}

fn unexpectedArgument(arg: []const u8) noreturn {
    printErr("Error: unexpected argument '");
    printErr(arg);
    printErr("'\n");
    sysExit(1);
}

/// Machine-readable output mode. `--json` is shorthand for the whole CLI
/// switching to JSON envelopes; `--diagnostics=<fmt>` only changes how
/// diagnostics are rendered. Both are accepted by every command.
var cli_json: bool = false;

fn parseDiagFormatFlag(args: []const []const u8, idx: *usize) bool {
    const arg = args[idx.*];
    if (eql(arg, "--json")) {
        cli_json = true;
        diag_mod.default_format = .json;
        return true;
    }
    if (parseFlagValue(args, idx, "--diagnostics=", "--diagnostics")) |spec| {
        const fmt = diag_mod.Format.parse(spec) orelse {
            printErr("Error: unknown diagnostics format '");
            printErr(spec);
            printErr("' (expected human, short, or json)\n");
            sysExit(1);
        };
        diag_mod.default_format = fmt;
        if (fmt == .json) cli_json = true;
        return true;
    }
    return false;
}

fn parseOptFlag(arg: []const u8) ?OptLevel {
    if (eql(arg, "-O0")) return .O0;
    if (eql(arg, "-O1")) return .O1;
    if (eql(arg, "-O2")) return .O2;
    return null;
}

fn parseFlagValue(args: []const []const u8, idx: *usize, prefix_eq: []const u8, exact: []const u8) ?[]const u8 {
    const arg = args[idx.*];
    if (std.mem.startsWith(u8, arg, prefix_eq)) {
        return arg[prefix_eq.len..];
    }
    if (eql(arg, exact)) {
        if (idx.* + 1 >= args.len) {
            printErr("Error: missing value after '");
            printErr(exact);
            printErr("'\n");
            sysExit(1);
        }
        idx.* += 1;
        return args[idx.*];
    }
    return null;
}

fn parseTargetOrDie(spec: []const u8) Target {
    return Target.parse(spec) orelse {
        printErr("Error: unsupported target '");
        printErr(spec);
        printErr("' (run 'lir targets' for supported targets)\n");
        sysExit(1);
    };
}

fn parseBackendOrDie(spec: []const u8) BackendKind {
    return BackendKind.parse(spec) orelse {
        printErr("Error: unknown backend '");
        printErr(spec);
        printErr("' (expected auto, native, wasm, c, vm, or nvptx)\n");
        sysExit(1);
    };
}

fn parseCpuModeOrDie(spec: []const u8) Backend.CpuMode {
    if (eql(spec, "baseline") or eql(spec, "portable") or eql(spec, "generic")) return .baseline;
    // avx512vnni requests the runtime-dispatched AVX-512_VNNI path for
    // @vnni_dot_u8_i8 explicitly; dispatch is CPUID-probed either way, so
    // this is the host mode with the intent spelled out (scalar fallback
    // on CPUs without AVX-512_VNNI, never an illegal instruction).
    if (eql(spec, "host") or eql(spec, "native") or eql(spec, "avx512vnni") or eql(spec, "avx512-vnni") or eql(spec, "vnni")) return .host;
    printErr("Error: unknown cpu mode '");
    printErr(spec);
    printErr("' (expected host, avx512vnni, or baseline)\n");
    sysExit(1);
}

// ════════════════════════════════════════════════════════════════════════════
// CLI Commands
// ════════════════════════════════════════════════════════════════════════════

fn selectInput(input: ?[]const u8, test_mode: bool) manifest.Selection {
    return manifest.select(std.heap.page_allocator, input, test_mode) catch |err| {
        printErr("Error: cannot resolve project input: ");
        printErr(@errorName(err));
        printErr(". Use a source file, or a project directory containing project.manifest.\n");
        sysExit(1);
    };
}

fn cmdBuild(args: []const []const u8) void {
    var input_file: ?[]const u8 = null;
    var output_file: ?[]const u8 = null;
    var opt_level: OptLevel = .O2;
    var target = Target.host();
    var backend_kind: BackendKind = .auto;
    var emit_ir = false;
    var emit_c = false;
    var emit_cl = false;
    var cpu_mode: Backend.CpuMode = .host;
    var fast_math = false;

    var idx: usize = 0;
    while (idx < args.len) : (idx += 1) {
        const arg = args[idx];
        if (eql(arg, "-o")) {
            if (idx + 1 >= args.len) {
                printErr("Error: missing path after '-o'\n");
                sysExit(1);
            }
            idx += 1;
            output_file = args[idx];
        } else if (parseFlagValue(args, &idx, "--target=", "--target")) |spec| {
            target = parseTargetOrDie(spec);
        } else if (parseFlagValue(args, &idx, "--backend=", "--backend")) |spec| {
            backend_kind = parseBackendOrDie(spec);
        } else if (parseOptFlag(arg)) |ol| {
            opt_level = ol;
        } else if (eql(arg, "--emit-ir")) {
            emit_ir = true;
        } else if (parseFlagValue(args, &idx, "--cpu=", "--cpu")) |spec| {
            cpu_mode = parseCpuModeOrDie(spec);
        } else if (eql(arg, "--emit-c")) {
            emit_c = true;
        } else if (eql(arg, "--emit-cl")) {
            emit_cl = true;
        } else if (eql(arg, "--fast-math")) {
            fast_math = true;
        } else if (parseDiagFormatFlag(args, &idx)) {
            // handled
        } else if (arg.len > 0 and arg[0] == '-') {
            printErr("Error: unknown option '");
            printErr(arg);
            printErr("'\n");
            sysExit(1);
        } else if (input_file == null) {
            input_file = arg;
        } else {
            printErr("Error: unexpected extra positional argument '");
            printErr(arg);
            printErr("'\n");
            sysExit(1);
        }
    }

    const selection = selectInput(input_file, false);
    defer selection.deinit(std.heap.page_allocator);
    const in_path = selection.input;

    const alloc = std.heap.page_allocator;
    const source_buf = util.readFileAlloc(alloc, in_path) catch {
        printErr("Error: cannot read source file '");
        printErr(in_path);
        printErr("'\n");
        sysExit(1);
    };
    defer alloc.free(source_buf);

    var compiler = Compiler.initForTarget(source_buf, in_path, opt_level, target, backend_kind);
    compiler.emit_ir = emit_ir;
    compiler.emit_c = emit_c;
    compiler.emit_cl = emit_cl;
    compiler.cpu_mode = cpu_mode;
    compiler.fast_math = fast_math;
    compiler.diag_format = diag_mod.default_format;
    const result = compiler.compile() catch |err| {
        if (cli_json) {
            printStr("{\"schema\":\"lir.build.v1\",\"status\":\"error\",\"input\":");
            printJsonEscaped(in_path);
            printStr(",\"error\":\"");
            printStr(@errorName(err));
            printStr("\"}\n");
            sysExit(1);
        }
        printErr("Compilation failed: ");
        printErr(@errorName(err));
        printErr("\n");
        printErrorHint(err);
        sysExit(1);
    };
    defer alloc.free(result);

    const default_output = std.fmt.allocPrint(alloc, "{s}{s}{s}", .{
        selection.output_base orelse "a",
        if (emit_cl) ".cl" else if (emit_c) ".c" else ".out",
        if (emit_c or emit_cl) "" else target.exeSuffix(),
    }) catch sysExit(1);
    defer alloc.free(default_output);
    const resolved_out = output_file orelse default_output;

    const mode: u64 = if (emit_c or emit_cl or target.os == .wasi or target.arch == .nvptx) 0o644 else 0o755;
    if (!util.writeFileAtomic(resolved_out, result, mode)) {
        printErr("Error: cannot write '");
        printErr(resolved_out);
        printErr("'\n");
        sysExit(1);
    }

    if (cli_json) {
        // Machine contract: a single JSON object on stdout describing the build.
        var tbuf: [64]u8 = undefined;
        printStr("{\"schema\":\"lir.build.v1\",\"status\":\"ok\",\"input\":");
        printJsonEscaped(in_path);
        printStr(",\"output\":");
        printJsonEscaped(resolved_out);
        printStr(",\"bytes\":");
        printUsize(result.len);
        printStr(",\"backend\":\"");
        printStr(target.resolveBackend(backend_kind).name());
        printStr("\",\"target\":\"");
        printStr(target.triple(&tbuf));
        printStr("\",\"optimization\":\"");
        printStr(@tagName(opt_level));
        printStr("\"}\n");
        return;
    }

    printStr(if (emit_cl) "Emitted OpenCL C " else if (emit_c) "Emitted C11 " else "Compiled ");
    printStr(in_path);
    printStr(" -> ");
    printStr(resolved_out);
    printStr(" (");
    printUsize(result.len);
    printStr(" bytes)\n");
}

fn cmdCheck(args: []const []const u8) void {
    var in_path: ?[]const u8 = null;
    var target = Target.host();
    var idx: usize = 0;
    while (idx < args.len) : (idx += 1) {
        const arg = args[idx];
        if (parseFlagValue(args, &idx, "--target=", "--target")) |spec| {
            target = parseTargetOrDie(spec);
        } else if (parseDiagFormatFlag(args, &idx)) {
            // handled
        } else if (arg.len > 0 and arg[0] == '-') {
            printErr("Error: unknown option '");
            printErr(arg);
            printErr("'\n");
            sysExit(1);
        } else if (in_path == null) {
            in_path = arg;
        } else {
            unexpectedArgument(arg);
        }
    }
    const selection = selectInput(in_path, false);
    defer selection.deinit(std.heap.page_allocator);
    const file = selection.input;
    const alloc = std.heap.page_allocator;
    const source_buf = util.readFileAlloc(alloc, file) catch {
        printErr("Error: cannot read source file '");
        printErr(file);
        printErr("'\n");
        sysExit(1);
    };
    defer alloc.free(source_buf);

    var compiler = Compiler.initForTarget(source_buf, file, .O2, target, .auto);
    compiler.diag_format = diag_mod.default_format;
    var tbuf: [64]u8 = undefined;
    compiler.check() catch |err| {
        if (cli_json) {
            printStr("{\"schema\":\"lir.check.v1\",\"status\":\"error\",\"file\":");
            printJsonEscaped(file);
            printStr(",\"target\":\"");
            printStr(target.triple(&tbuf));
            printStr("\",\"error\":\"");
            printStr(@errorName(err));
            printStr("\"}\n");
            sysExit(1);
        }
        printErr("Check failed: ");
        printErr(@errorName(err));
        printErr("\n");
        sysExit(1);
    };
    if (cli_json) {
        printStr("{\"schema\":\"lir.check.v1\",\"status\":\"ok\",\"file\":");
        printJsonEscaped(file);
        printStr(",\"target\":\"");
        printStr(target.triple(&tbuf));
        printStr("\"}\n");
        return;
    }
    printStr("OK: ");
    printStr(file);
    printStr("\n");
}

fn cmdIr(args: []const []const u8) void {
    var input_file: ?[]const u8 = null;
    var opt_level: OptLevel = .O2;
    var target = Target.host();

    var idx: usize = 0;
    while (idx < args.len) : (idx += 1) {
        const arg = args[idx];
        if (parseOptFlag(arg)) |ol| {
            opt_level = ol;
        } else if (parseFlagValue(args, &idx, "--target=", "--target")) |spec| {
            target = parseTargetOrDie(spec);
        } else if (arg.len > 0 and arg[0] == '-') {
            unexpectedArgument(arg);
        } else if (input_file == null) {
            input_file = arg;
        } else {
            unexpectedArgument(arg);
        }
    }
    const selection = selectInput(input_file, false);
    defer selection.deinit(std.heap.page_allocator);
    const in_path = selection.input;
    const alloc = std.heap.page_allocator;
    const source_buf = util.readFileAlloc(alloc, in_path) catch {
        printErr("Error: cannot read source file\n");
        sysExit(1);
    };
    defer alloc.free(source_buf);

    var compiler = Compiler.initForTarget(source_buf, in_path, opt_level, target, .auto);
    compiler.emit_ir = true;
    compiler.check() catch |err| {
        printErr("IR generation failed: ");
        printErr(@errorName(err));
        printErr("\n");
        sysExit(1);
    };
}

fn dumpNode(ast: *const parser_mod.AST, source: []const u8, idx: u32, depth: usize) void {
    if (idx == 0 or idx >= ast.count) return;
    const n = ast.nodes[idx];
    var d: usize = 0;
    while (d < depth) : (d += 1) printStr("  ");

    printStr(@tagName(n.kind));
    if (n.text_len > 0 and n.text_start + n.text_len <= source.len) {
        printStr(" '");
        printStr(source[n.text_start..][0..n.text_len]);
        printStr("'");
    }
    if (n.kind == .int_literal) {
        var buf: [32]u8 = undefined;
        const s = std.fmt.bufPrint(&buf, " {d}", .{n.int_val}) catch "";
        printStr(s);
    }
    printStr("\n");

    if (n.kind == .fn_decl) {
        var p = n.child0;
        while (p != 0) : (p = ast.nodes[p].child1) {
            dumpNode(ast, source, p, depth + 1);
        }
        if (n.child2 != 0) dumpNode(ast, source, n.child2, depth + 1);
    } else if (n.kind == .block) {
        var s = n.child0;
        while (s != 0) {
            dumpNode(ast, source, s, depth + 1);
            s = ast.stmt_chains[s];
        }
    } else {
        if (n.child0 != 0) dumpNode(ast, source, n.child0, depth + 1);
        if (n.child1 != 0) dumpNode(ast, source, n.child1, depth + 1);
        if (n.child2 != 0) dumpNode(ast, source, n.child2, depth + 1);
    }
}

pub fn dumpAST(ast: *const parser_mod.AST, source: []const u8) void {
    printStr("=== LIR Abstract Syntax Tree ===\n\n");
    if (ast.struct_count > 0) {
        printStr("Structs:\n");
        for (0..@min(ast.struct_count, ast.struct_defs.len)) |i| {
            const sd = ast.struct_defs[i];
            const name = if (sd.source_id < ast.source_count)
                ast.nodeTextSrcFrom(sd.name_start, sd.name_len, sd.source_id)
            else
                source[sd.name_start..][0..sd.name_len];
            printStr("  struct ");
            printStr(name);
            printStr(" (fields: ");
            printUsize(sd.field_count);
            printStr(", total_size: ");
            printUsize(sd.total_size);
            printStr(" bytes)\n");
            for (0..@min(sd.field_count, sd.fields.len)) |fi| {
                const f = sd.fields[fi];
                const fname = if (sd.source_id < ast.source_count)
                    ast.nodeTextSrcFrom(f.name_start, f.name_len, sd.source_id)
                else
                    source[f.name_start..][0..f.name_len];
                printStr("    - ");
                printStr(fname);
                printStr(" (offset: ");
                printUsize(f.offset);
                printStr(")\n");
            }
        }
        printStr("\n");
    }
    if (ast.enum_count > 0) {
        printStr("Enums:\n");
        for (0..@min(ast.enum_count, ast.enum_defs.len)) |i| {
            const ed = ast.enum_defs[i];
            const name = if (ed.source_id < ast.source_count)
                ast.nodeTextSrcFrom(ed.name_start, ed.name_len, ed.source_id)
            else
                source[ed.name_start..][0..ed.name_len];
            printStr("  enum ");
            printStr(name);
            printStr(" (variants: ");
            printUsize(ed.variant_count);
            printStr(")\n");
        }
        printStr("\n");
    }
    printStr("Nodes Hierarchy:\n");
    var ni: u32 = 1;
    while (ni < ast.count) : (ni += 1) {
        const n = ast.nodes[ni];
        if (n.kind == .fn_decl) {
            dumpNode(ast, source, ni, 1);
        }
    }
}

fn cmdAst(args: []const []const u8) void {
    var in_path: ?[]const u8 = null;
    var idx: usize = 0;
    while (idx < args.len) : (idx += 1) {
        const arg = args[idx];
        if (arg.len > 0 and arg[0] == '-') {
            printErr("Error: unknown option '");
            printErr(arg);
            printErr("'\n");
            sysExit(1);
        } else if (in_path == null) {
            in_path = arg;
        } else {
            unexpectedArgument(arg);
        }
    }
    const selection = selectInput(in_path, false);
    defer selection.deinit(std.heap.page_allocator);
    const file = selection.input;
    const alloc = std.heap.page_allocator;
    const source_buf = util.readFileAlloc(alloc, file) catch {
        printErr("Error: cannot read source file '");
        printErr(file);
        printErr("'\n");
        sysExit(1);
    };
    defer alloc.free(source_buf);

    var diag = diag_mod.DiagList.init();
    const lexer = alloc.create(lex.Lexer) catch {
        printErr("Error: out of memory\n");
        sysExit(1);
    };
    defer alloc.destroy(lexer);
    lexer.initInPlace(source_buf);
    lexer.tokenize();
    if (lexer.overflowed) {
        printErr("Error: token capacity exceeded (maximum ");
        printErr(std.fmt.comptimePrint("{d}", .{lex.MAX_TOKENS}));
        printErr(" tokens) in '");
        printErr(file);
        printErr("'\n");
        sysExit(1);
    }

    const ast = alloc.create(parser_mod.AST) catch {
        printErr("Error: out of memory\n");
        sysExit(1);
    };
    defer alloc.destroy(ast);
    ast.initInPlace();
    ast.sources[0] = source_buf;
    ast.source_count = 1;

    var parser = parser_mod.Parser{
        .lex = lexer,
        .pos = 0,
        .ast = ast,
        .src = source_buf,
        .source_id = 0,
        .diag = &diag,
    };
    parser.parse();

    if (diag.hasErrors()) {
        diag.emitAll(file, source_buf);
        sysExit(1);
    }

    dumpAST(ast, source_buf);
}

pub fn cmdExplain(args: []const []const u8) void {
    explain_mod.run(args);
}

fn findExeInPath(alloc: std.mem.Allocator, name: []const u8) ?[]u8 {
    const path_env = alloc.dupe(u8, util.getEnv("PATH") orelse return null) catch return null;
    defer alloc.free(path_env);
    const sep: u8 = if (builtin.os.tag == .windows) ';' else ':';
    var it = std.mem.splitScalar(u8, path_env, sep);
    while (it.next()) |dir| {
        if (dir.len == 0) continue;
        const full = std.fs.path.join(alloc, &.{ dir, name }) catch continue;
        if (util.fileExists(full)) return full;
        alloc.free(full);
    }
    return null;
}

fn executeCompiledArtifact(
    alloc: std.mem.Allocator,
    compiler: *Compiler,
    prog_args: []const []const u8,
) void {
    const resolved_backend = compiler.target.resolveBackend(compiler.backend_kind);
    if (resolved_backend == .vm) {
        var vm_argv = std.ArrayListUnmanaged([]const u8).empty;
        defer vm_argv.deinit(alloc);
        vm_argv.append(alloc, compiler.filename) catch sysExit(1);
        for (prog_args) |pa| vm_argv.append(alloc, pa) catch sysExit(1);
        const res = compiler.runInVM(vm_argv.items, false) catch |err| {
            printErr("VM execution failed: ");
            printErr(@errorName(err));
            printErr("\n");
            sysExit(1);
        };
        if (res.trapped) {
            // Never exit silently on a trapped run: name the budget or fault
            // that stopped the guest (Issue #4 — a bare exit code 124 with no
            // message is indistinguishable from an external timeout).
            switch (res.trap_kind) {
                .step_limit => printErr("VM stopped: instruction budget exhausted after "),
                .wall_time => printErr("VM stopped: wall-clock budget exhausted after "),
                .trap => printErr("VM trapped: "),
                .memory_fault => printErr("VM memory fault: "),
                .stack_overflow => printErr("VM stack overflow: "),
                else => printErr("VM execution stopped: "),
            }
            var num_buf: [24]u8 = undefined;
            const steps_str = std.fmt.bufPrint(&num_buf, "{d}", .{res.steps}) catch "?";
            printErr(steps_str);
            switch (res.trap_kind) {
                .step_limit => printErr(" steps (raise with --max-steps=N)\n"),
                .wall_time => printErr(" steps (raise with --timeout-ms=M)\n"),
                else => printErr(" steps\n"),
            }
        }
        if (res.exit_code != 0) sysExit(@bitCast(res.exit_code));
        return;
    }

    const result = compiler.compile() catch |err| {
        printErr("Compilation failed: ");
        printErr(@errorName(err));
        printErr("\n");
        printErrorHint(err);
        sysExit(1);
    };
    defer alloc.free(result);

    var tdir_buf: [256]u8 = undefined;
    const tdir = util.getTempDir(&tdir_buf);
    const pid = util.sysGetPid();
    const rand_id = util.randomU64();
    const tmp_out = std.fmt.allocPrint(alloc, "{s}/lir_run_{d}_{x}{s}", .{ tdir, pid, rand_id, compiler.target.exeSuffix() }) catch {
        printErr("Error: cannot format temp executable path\n");
        sysExit(1);
    };
    defer {
        std.Io.Dir.cwd().deleteFile(util.io(), tmp_out) catch {};
        alloc.free(tmp_out);
    }

    if (!util.writeFileAtomic(tmp_out, result, 0o700)) {
        printErr("Error: cannot write temp executable\n");
        sysExit(1);
    }

    if (compiler.target.os == .wasi or resolved_backend == .native_wasm) {
        var child_argv = std.ArrayListUnmanaged([]const u8).empty;
        defer child_argv.deinit(alloc);

        if (findExeInPath(alloc, if (builtin.os.tag == .windows) "wasmtime.exe" else "wasmtime")) |wt| {
            defer alloc.free(wt);
            child_argv.append(alloc, wt) catch sysExit(1);
            child_argv.append(alloc, tmp_out) catch sysExit(1);
            for (prog_args) |pa| child_argv.append(alloc, pa) catch sysExit(1);
            // spawn (not run): the guest's stdout/stderr must stream to ours,
            // exactly like the native path below.
            var wt_child = std.process.spawn(util.io(), .{ .argv = child_argv.items, .environ_map = util.environRef() }) catch {
                printErr("Error: failed to execute wasmtime\n");
                sysExit(1);
            };
            const term = wt_child.wait(util.io()) catch {
                printErr("Error: failed to wait for wasmtime\n");
                sysExit(1);
            };
            std.Io.Dir.cwd().deleteFile(util.io(), tmp_out) catch {};
            switch (term) {
                .exited => |code| if (code != 0) sysExit(@intCast(code)),
                .signal => |sig| sysExit(@intCast(128 +% @backingInt(sig))),
                else => sysExit(1),
            }
            return;
        }
        if (findExeInPath(alloc, if (builtin.os.tag == .windows) "node.exe" else "node")) |node_exe| {
            defer alloc.free(node_exe);
            const script = "import{readFileSync}from'fs';import{WASI}from'wasi';const a=process.argv.slice(1);const w=new WASI({version:'preview1',args:a,env:process.env});const m=await WebAssembly.compile(readFileSync(a[0]));const i=await WebAssembly.instantiate(m,w.getImportObject());process.exitCode=w.start(i);";
            child_argv.append(alloc, node_exe) catch sysExit(1);
            child_argv.append(alloc, "--input-type=module") catch sysExit(1);
            child_argv.append(alloc, "-e") catch sysExit(1);
            child_argv.append(alloc, script) catch sysExit(1);
            child_argv.append(alloc, tmp_out) catch sysExit(1);
            for (prog_args) |pa| child_argv.append(alloc, pa) catch sysExit(1);
            var node_child = std.process.spawn(util.io(), .{ .argv = child_argv.items, .environ_map = util.environRef() }) catch {
                printErr("Error: failed to execute node WASI runner\n");
                sysExit(1);
            };
            const term = node_child.wait(util.io()) catch {
                printErr("Error: failed to wait for node WASI runner\n");
                sysExit(1);
            };
            std.Io.Dir.cwd().deleteFile(util.io(), tmp_out) catch {};
            switch (term) {
                .exited => |code| if (code != 0) sysExit(@intCast(code)),
                .signal => |sig| sysExit(@intCast(128 +% @backingInt(sig))),
                else => sysExit(1),
            }
            return;
        }
        printErr("Error: no WASI runtime found (install wasmtime or node); use --backend=vm or 'lir build --target=wasm'\n");
        sysExit(1);
    }

    if (!compiler.target.isHost()) {
        printErr("Error: cannot execute non-host binary directly; use --backend=vm to run on host or 'lir build --target=...' to emit binary\n");
        sysExit(1);
    }

    var child_argv = std.ArrayListUnmanaged([]const u8).empty;
    defer child_argv.deinit(alloc);
    child_argv.append(alloc, tmp_out) catch sysExit(1);
    for (prog_args) |pa| child_argv.append(alloc, pa) catch sysExit(1);

    var child = std.process.spawn(util.io(), .{ .argv = child_argv.items, .environ_map = util.environRef() }) catch {
        printErr("Error: failed to execute compiled program\n");
        sysExit(1);
    };
    const term = child.wait(util.io()) catch {
        printErr("Error: failed to wait for compiled program\n");
        sysExit(1);
    };
    std.Io.Dir.cwd().deleteFile(util.io(), tmp_out) catch {};
    switch (term) {
        .exited => |code| if (code != 0) sysExit(@intCast(code)),
        .signal => |sig| sysExit(@intCast(128 +% @backingInt(sig))),
        else => sysExit(1),
    }
}

fn cmdRun(args: []const []const u8) void {
    var input_file: ?[]const u8 = null;
    var opt_level: OptLevel = .O2;
    var target = Target.host();
    var backend_kind: BackendKind = .auto;
    var cpu_mode: Backend.CpuMode = .host;
    var fast_math = false;
    var prog_args_start: usize = args.len;
    // VM resource budgets (--backend=vm). Must be > 0: the limits exist so a
    // runaway guest program cannot pin the host, and a flag that disables
    // them would reintroduce exactly that (Issue #4).
    var vm_max_steps: u64 = backend_mod.DEFAULT_VM_MAX_STEPS;
    var vm_max_wall_ms: u64 = backend_mod.DEFAULT_VM_MAX_WALL_MS;

    var idx: usize = 0;
    while (idx < args.len) : (idx += 1) {
        const arg = args[idx];
        if (eql(arg, "--")) {
            prog_args_start = idx + 1;
            break;
        } else if (parseFlagValue(args, &idx, "--target=", "--target")) |spec| {
            target = parseTargetOrDie(spec);
        } else if (parseFlagValue(args, &idx, "--backend=", "--backend")) |spec| {
            backend_kind = parseBackendOrDie(spec);
        } else if (parseFlagValue(args, &idx, "--cpu=", "--cpu")) |spec| {
            cpu_mode = parseCpuModeOrDie(spec);
        } else if (eql(arg, "--fast-math")) {
            fast_math = true;
        } else if (parseFlagValue(args, &idx, "--max-steps=", "--max-steps")) |spec| {
            vm_max_steps = parseBudgetOrDie(spec, "--max-steps");
        } else if (parseFlagValue(args, &idx, "--timeout-ms=", "--timeout-ms")) |spec| {
            vm_max_wall_ms = parseBudgetOrDie(spec, "--timeout-ms");
        } else if (parseOptFlag(arg)) |ol| {
            opt_level = ol;
        } else if (arg.len > 0 and arg[0] == '-' and input_file == null) {
            printErr("Error: unknown option '");
            printErr(arg);
            printErr("'\n");
            sysExit(1);
        } else if (input_file == null) {
            input_file = arg;
        } else {
            prog_args_start = idx;
            break;
        }
    }

    if ((target.arch == .nvptx or backend_kind == .nvptx) and backend_kind != .vm) {
        printErr("Error: the nvptx backend emits PTX for an sm_90a GPU and cannot execute here; use 'lir build --target=nvptx-sm90a -o out.ptx', or run with --backend=vm for the CPU reference semantics.\n");
        sysExit(1);
    }

    const selection = selectInput(input_file, false);
    defer selection.deinit(std.heap.page_allocator);
    const in_path = selection.input;

    const alloc = std.heap.page_allocator;
    const source_buf = util.readFileAlloc(alloc, in_path) catch {
        printErr("Error: cannot read source file\n");
        sysExit(1);
    };
    defer alloc.free(source_buf);

    var compiler = Compiler.initForTarget(source_buf, in_path, opt_level, target, backend_kind);
    compiler.vm_max_steps = vm_max_steps;
    compiler.vm_max_wall_ms = vm_max_wall_ms;
    compiler.cpu_mode = cpu_mode;
    compiler.fast_math = fast_math;
    const prog_args = if (prog_args_start < args.len) args[prog_args_start..] else &[_][]const u8{};
    executeCompiledArtifact(alloc, &compiler, prog_args);
}

fn parseBudgetOrDie(spec: []const u8, flag: []const u8) u64 {
    const parsed = std.fmt.parseInt(u64, spec, 10) catch {
        printErr("Error: ");
        printErr(flag);
        printErr(" expects a positive integer, got '");
        printErr(spec);
        printErr("'\n");
        sysExit(1);
    };
    if (parsed == 0) {
        printErr("Error: ");
        printErr(flag);
        printErr(" must be > 0; the VM resource budget cannot be disabled\n");
        sysExit(1);
    }
    return parsed;
}

fn cmdInit(name: []const u8, for_agents: bool) void {
    project.create(std.Io.Dir.cwd(), name) catch |err| {
        printErr("Error: cannot initialize project '");
        printErr(name);
        printErr("': ");
        printErr(@errorName(err));
        printErr(" (use a new directory name; existing work is never overwritten)\n");
        sysExit(1);
    };
    if (for_agents) {
        project.addAgentScaffold(std.Io.Dir.cwd(), name) catch |err| {
            printErr("Error: cannot write AI scaffolding: ");
            printErr(@errorName(err));
            printErr("\n");
            sysExit(1);
        };
    }
    printStr("Created ");
    printStr(name);
    printStr("/project.manifest, src/main.lir, src/lib.lir, src/tests.lir and .gitignore");
    if (for_agents) printStr(", AGENTS.md, lir.agent.json");
    printStr("\n\nNext: cd ");
    printStr(name);
    printStr(" && lir run\n");
}

fn cmdTest(args: []const []const u8) void {
    var arg_path: ?[]const u8 = null;
    var opt_level: OptLevel = .O2;
    var target = Target.host();
    var backend_kind: BackendKind = .auto;

    var idx: usize = 0;
    while (idx < args.len) : (idx += 1) {
        const s = args[idx];
        if (eql(s, "--help") or eql(s, "-h")) {
            printStr("Usage: lir test [file|dir] [-O0|-O1|-O2] [--target <triple>] [--backend <kind>]\n");
            return;
        } else if (parseFlagValue(args, &idx, "--target=", "--target")) |spec| {
            target = parseTargetOrDie(spec);
        } else if (parseFlagValue(args, &idx, "--backend=", "--backend")) |spec| {
            backend_kind = parseBackendOrDie(spec);
        } else if (parseOptFlag(s)) |ol| {
            opt_level = ol;
        } else if (s.len > 0 and s[0] == '-') {
            printErr("Error: unknown option '");
            printErr(s);
            printErr("'\n");
            sysExit(1);
        } else if (arg_path == null) {
            arg_path = s;
        } else {
            unexpectedArgument(s);
        }
    }
    const selection = selectInput(arg_path, true);
    defer selection.deinit(std.heap.page_allocator);
    const test_path = selection.input;
    printStr("Running tests in ");
    printStr(test_path);
    printStr("...\n");

    const alloc = std.heap.page_allocator;
    const source_buf = util.readFileAlloc(alloc, test_path) catch {
        printErr("Error: cannot read test file '");
        printErr(test_path);
        printErr("'\n");
        sysExit(1);
    };
    defer alloc.free(source_buf);

    var compiler = Compiler.initForTarget(source_buf, test_path, opt_level, target, backend_kind);
    compiler.test_mode = true;
    executeCompiledArtifact(alloc, &compiler, &[_][]const u8{});
}

fn cmdInstall() void {
    const alloc = std.heap.page_allocator;
    const exe_path = std.process.executablePathAlloc(util.io(), alloc) catch {
        printErr("Error: cannot locate current executable\n");
        sysExit(1);
    };
    defer alloc.free(exe_path);

    const bin_buf = util.readFileAlloc(alloc, exe_path) catch {
        printErr("Error: cannot read executable contents\n");
        sysExit(1);
    };
    defer alloc.free(bin_buf);

    if (comptime builtin.os.tag != .windows) {
        const target_path = "/usr/local/bin/lir";
        if (util.writeFileAtomic(target_path, bin_buf, 0o755)) {
            printStr("Installed LIR to /usr/local/bin/lir\n");
            return;
        }
    }

    var home_buf: [512]u8 = undefined;
    const home_opt = util.getEnvVar("HOME", &home_buf) orelse util.getEnvVar("USERPROFILE", &home_buf);
    if (home_opt) |home| {
        const bin_dir = std.fmt.allocPrint(alloc, "{s}/.lir/bin", .{home}) catch sysExit(1);
        defer alloc.free(bin_dir);
        std.Io.Dir.cwd().createDirPath(util.io(), bin_dir) catch {};
        const exe_name = if (builtin.os.tag == .windows) "lir.exe" else "lir";
        const exe_target = std.fmt.allocPrint(alloc, "{s}/{s}", .{ bin_dir, exe_name }) catch sysExit(1);
        defer alloc.free(exe_target);
        if (util.writeFileAtomic(exe_target, bin_buf, 0o755)) {
            printStr("Installed LIR to ");
            printStr(exe_target);
            printStr("\n");
            return;
        }
    }
    printErr("Error: failed to install LIR binary\n");
    sysExit(1);
}
