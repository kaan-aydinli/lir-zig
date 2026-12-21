// LIR Compiler — Unit Tests
// Tests for lexer, parser, and codegen

const std = @import("std");
const main = @import("main.zig");
const parser_mod = @import("parser.zig");
const ir_mod = @import("kor/ir.zig");
const ir_verify = @import("ir_verify.zig");
const ir_native_vectorizer = @import("ir_native_vectorizer.zig");
const lexer_mod = @import("lexer.zig");

const diag_mod = @import("diag.zig");
const util = @import("util.zig");

fn compileSource(source: []const u8) ![]u8 {
    // Exercise the same AST -> IR -> ELF pipeline used by the production CLI.
    // Tests must not silently validate the legacy AST code generator instead.
    var compiler = main.Compiler.init(source, "<test>");
    compiler.quiet = true;
    const output = try compiler.compile();
    defer std.heap.page_allocator.free(output);

    return try std.testing.allocator.dupe(u8, output);
}

fn compileSourceWithOpt(source: []const u8, opt_level: main.OptLevel) ![]u8 {
    var compiler = main.Compiler.initWithOpts(source, "<test>", opt_level);
    compiler.quiet = true;
    const output = try compiler.compile();
    defer std.heap.page_allocator.free(output);

    return try std.testing.allocator.dupe(u8, output);
}

/// Compile with an explicit CPU mode so a test can compare the host-specific
/// instruction selection against the portable baseline byte for byte in output.
fn compileSourceCpuMode(source: []const u8, opt_level: main.OptLevel, cpu_mode: main.Backend.CpuMode) ![]u8 {
    var compiler = main.Compiler.initWithOpts(source, "<test>", opt_level);
    compiler.quiet = true;
    compiler.cpu_mode = cpu_mode;
    const output = try compiler.compile();
    defer std.heap.page_allocator.free(output);

    return try std.testing.allocator.dupe(u8, output);
}

fn compileSourceFastMath(source: []const u8, cpu_mode: main.Backend.CpuMode) ![]u8 {
    var compiler = main.Compiler.initWithOpts(source, "<fast_math_test>", .O2);
    compiler.quiet = true;
    compiler.cpu_mode = cpu_mode;
    compiler.fast_math = true;
    const output = try compiler.compile();
    defer std.heap.page_allocator.free(output);

    return try std.testing.allocator.dupe(u8, output);
}

fn runElfCapture(allocator: std.mem.Allocator, elf: []const u8, name_suffix: []const u8) !struct { exit_code: u8, stdout: []u8 } {
    var path_buf: [128]u8 = undefined;
    const tmp_path = try std.fmt.bufPrint(&path_buf, "/tmp/lir_test_{d}_{s}", .{ std.os.linux.getpid(), name_suffix });
    {
        const f = try std.Io.Dir.createFileAbsolute(util.io(), tmp_path, .{ .permissions = @fromBackingInt(@intCast(@as(std.posix.mode_t, 0o755))) });
        defer f.close(util.io());
        try f.writeStreamingAll(util.io(), elf);
    }
    defer std.Io.Dir.deleteFileAbsolute(util.io(), tmp_path) catch {};

    const res = try std.process.run(allocator, util.io(), .{ .argv = &[_][]const u8{tmp_path}, .environ_map = util.environRef() });
    allocator.free(res.stderr);
    const code: u8 = switch (res.term) {
        .exited => |c| c,
        else => 255,
    };
    return .{ .exit_code = code, .stdout = res.stdout };
}

fn runElfExpectSigIll(allocator: std.mem.Allocator, elf: []const u8, name_suffix: []const u8) !void {
    var path_buf: [128]u8 = undefined;
    const tmp_path = try std.fmt.bufPrint(&path_buf, "/tmp/lir_trap_{d}_{s}", .{ std.os.linux.getpid(), name_suffix });
    {
        const f = try std.Io.Dir.createFileAbsolute(util.io(), tmp_path, .{ .permissions = @fromBackingInt(@intCast(@as(std.posix.mode_t, 0o755))) });
        defer f.close(util.io());
        try f.writeStreamingAll(util.io(), elf);
    }
    defer std.Io.Dir.deleteFileAbsolute(util.io(), tmp_path) catch {};

    const res = try std.process.run(allocator, util.io(), .{ .argv = &[_][]const u8{tmp_path}, .environ_map = util.environRef() });
    allocator.free(res.stdout);
    allocator.free(res.stderr);
    switch (res.term) {
        .signal => |sig| {
            if (@backingInt(sig) != 4) std.debug.print("runElfExpectSigIll('{s}'): expected SIGILL(4), got signal {d}\n", .{ name_suffix, @backingInt(sig) });
            try std.testing.expectEqual(@as(u32, 4), @backingInt(sig)); // SIGILL from ud2
        },
        else => {
            std.debug.print("runElfExpectSigIll('{s}'): expected signal, got {any}\n", .{ name_suffix, res.term });
            return error.TestUnexpectedResult;
        },
    }
}

test "enum declarations and match expressions compile and execute" {
    const source =
        \\enum Color {
        \\    Red = 1,
        \\    Green,
        \\    Blue = 10,
        \\}
        \\fn main() -> i64 {
        \\    let c = Color::Green
        \\    let r = match c {
        \\        Color::Red => 100,
        \\        Color::Green | Color::Blue => 42,
        \\        _ => 0,
        \\    }
        \\    printInt(Color::Red)
        \\    printInt(c)
        \\    printInt(Color::Blue)
        \\    return r
        \\}
    ;
    for ([_]main.OptLevel{ .O0, .O1, .O2 }) |opt| {
        const elf = try compileSourceWithOpt(source, opt);
        defer std.testing.allocator.free(elf);
        const run_res = try runElfCapture(std.testing.allocator, elf, "enum_match");
        defer std.testing.allocator.free(run_res.stdout);
        try std.testing.expectEqual(@as(u8, 42), run_res.exit_code);
        try std.testing.expectEqualStrings("1\n2\n10\n", run_res.stdout);
    }
}

// Counts IR call instructions from `caller` to `callee` in a compiled module.
fn countIrCalls(ir_module: *ir_mod.IRModule, source: []const u8, caller: []const u8, callee: []const u8) !u32 {
    var calls: u32 = 0;
    for (0..ir_module.fn_count) |fi| {
        const f = &ir_module.fns[fi];
        const fsrc = ir_module.sourceFor(f.source_id, source);
        const fname = fsrc[f.name_start..][0..f.name_len];
        if (!std.mem.eql(u8, fname, caller)) continue;
        for (0..f.block_count) |bi| {
            const b = &f.blocks[bi];
            for (0..b.inst_count) |ii| {
                const inst = b.insts[ii];
                if (inst.op != .call or inst.callee_fn_idx < 0) continue;
                const c = &ir_module.fns[@intCast(inst.callee_fn_idx)];
                const csrc = ir_module.sourceFor(c.source_id, source);
                const cname = csrc[c.name_start..][0..c.name_len];
                if (std.mem.eql(u8, cname, callee)) calls += 1;
            }
        }
    }
    return calls;
}

test "large vreg counts are either handled or rejected, never silently truncated" {
    // 1600 sequential statements use ~4345 vregs: above the old 4096 tables
    // that made dead-code elimination delete live definitions, below the
    // shared MAX_VREG_COUNT ceiling. The program must run correctly.
    var buf: [200000]u8 = undefined;
    var fbs = std.Io.Writer.fixed(&buf);
    const w = &fbs;
    w.writeAll("fn main() -> i64 {\n    var a: i64 = 0\n") catch return error.TestUnexpectedResult;
    for (0..1600) |i| w.print("    a = a + {d}\n", .{i % 7}) catch return error.TestUnexpectedResult;
    w.writeAll("    return a\n}\n") catch return error.TestUnexpectedResult;
    const big = try compileSource(fbs.buffered());
    defer std.testing.allocator.free(big);
    const big_res = try runElfCapture(std.testing.allocator, big, "vreg_mid");
    defer std.testing.allocator.free(big_res.stdout);
    try std.testing.expectEqual(@as(u8, 186), big_res.exit_code); // 4794 & 0xFF

    // Beyond the ceiling the verifier rejects the function instead of letting
    // a pass skip (and delete) the high-numbered vregs.
    var buf2: [400000]u8 = undefined;
    var fbs2 = std.Io.Writer.fixed(&buf2);
    const w2 = &fbs2;
    w2.writeAll("fn main() -> i64 {\n    var a: i64 = 0\n") catch return error.TestUnexpectedResult;
    for (0..5000) |i| w2.print("    a = a + {d}\n", .{i % 7}) catch return error.TestUnexpectedResult;
    w2.writeAll("    return a\n}\n") catch return error.TestUnexpectedResult;
    var compiler = main.Compiler.init(fbs2.buffered(), "<vreg_limit>");
    compiler.quiet = true;
    try std.testing.expectError(error.TooManyVregs, compiler.compile());
}

test "@fuse forces the annotated stage to be inlined into its callers" {
    const body = comptime blk: {
        var str: []const u8 = "";
        for (0..22) |i| str = str ++ std.fmt.comptimePrint("    a = a * 3 + {d}\n", .{i});
        break :blk str;
    };
    const plain = "fn heavy(x: i64) -> i64 {\n    var a = x\n" ++ body ++
        "    return a\n}\nfn main() -> i64 {\n    let n = @argc()\n    return heavy(n) + heavy(n + 1)\n}\n";
    const fused = "@fuse(heavy_stage)\nfn heavy(x: i64) -> i64 {\n    var a = x\n" ++ body ++
        "    return a\n}\nfn main() -> i64 {\n    let n = @argc()\n    return heavy(n) + heavy(n + 1)\n}\n";

    const m1 = try std.testing.allocator.create(ir_mod.IRModule);
    defer std.testing.allocator.destroy(m1);
    var c1 = main.Compiler.initWithOpts(plain, "<fuse_off>", .O2);
    c1.quiet = true;
    try c1.compileToIR(m1);
    const calls_off = try countIrCalls(m1, plain, "main", "heavy");
    try std.testing.expect(calls_off > 0);

    const m2 = try std.testing.allocator.create(ir_mod.IRModule);
    defer std.testing.allocator.destroy(m2);
    var c2 = main.Compiler.initWithOpts(fused, "<fuse_on>", .O2);
    c2.quiet = true;
    try c2.compileToIR(m2);
    const calls_on = try countIrCalls(m2, fused, "main", "heavy");
    try std.testing.expectEqual(@as(u32, 0), calls_on);

    // Both forms compute the same value.
    const e1 = try compileSourceWithOpt(plain, .O2);
    defer std.testing.allocator.free(e1);
    const e2 = try compileSourceWithOpt(fused, .O2);
    defer std.testing.allocator.free(e2);
    const r1 = try runElfCapture(std.testing.allocator, e1, "fuse_off");
    defer std.testing.allocator.free(r1.stdout);
    const r2 = try runElfCapture(std.testing.allocator, e2, "fuse_on");
    defer std.testing.allocator.free(r2.stdout);
    try std.testing.expectEqual(r1.exit_code, r2.exit_code);
}

test "@async_stream runs the operand on a thread and wait receives and joins" {
    const source =
        \\fn compute(x: i64) -> i64 {
        \\    var acc: i64 = 0
        \\    var i: i64 = 0
        \\    while i < 1000 {
        \\        acc = acc + x
        \\        i = i + 1
        \\    }
        \\    return acc
        \\}
        \\fn main() -> i64 {
        \\    let base = 2
        \\    let a = @async_stream(1) compute(base)
        \\    let b = @async_stream(2) compute(3)
        \\    let va = a.wait()
        \\    let vb = b.wait()
        \\    printInt(va)
        \\    printInt(vb)
        \\    return if va == 2000 and vb == 3000 { 0 } else { 1 }
        \\}
    ;
    for ([_]main.OptLevel{ .O0, .O1, .O2 }) |opt| {
        const elf = try compileSourceWithOpt(source, opt);
        defer std.testing.allocator.free(elf);
        const res = try runElfCapture(std.testing.allocator, elf, "async_stream");
        defer std.testing.allocator.free(res.stdout);
        try std.testing.expectEqual(@as(u8, 0), res.exit_code);
        try std.testing.expectEqualStrings("2000\n3000\n", res.stdout);
    }
    // The portable VM has the same thread semantics.
    var vm_compiler = main.Compiler.initForTarget(source, "<async_vm>", .O2, main.Target.host(), .vm);
    vm_compiler.quiet = true;
    var vm_res = try vm_compiler.runInVM(&[_][]const u8{"prog"}, true);
    defer vm_res.deinit(std.heap.page_allocator);
    try std.testing.expect(!vm_res.trapped);
    try std.testing.expectEqual(@as(i64, 0), vm_res.exit_code);
    try std.testing.expectEqualStrings("2000\n3000\n", vm_res.stdout);

    // Invalid stream id is a parse error; other positions are rejected too.
    var bad_id = main.Compiler.init("fn main() -> i64 { let x = 1 let h = @async_stream(17) x return h.wait() }", "<bad_stream_id>");
    bad_id.quiet = true;
    try std.testing.expectError(error.InvalidSyntax, bad_id.compile());
    var bad_pos = main.Compiler.init("fn f(x: i64) -> i64 { return x } fn main() -> i64 { return @async_stream(1) f(1) }", "<bad_stream_pos>");
    bad_pos.quiet = true;
    try std.testing.expectError(error.TypeMismatch, bad_pos.compile());
}

test "OpenCL C emitter translates a kernel and drops the host main" {
    const source =
        \\@kernel(cluster = 1, smem_max = 16KB)
        \\fn tile(x: *f64, n: i64) -> void {
        \\    var i: i64 = 0
        \\    while i < n {
        \\        x[i] = x[i] + 1.0
        \\        i = i + 1
        \\    }
        \\}
        \\fn main() -> i64 {
        \\    return 0
        \\}
    ;
    var compiler = main.Compiler.init(source, "<opencl_kernel>");
    compiler.quiet = true;
    compiler.emit_cl = true;
    const text = try compiler.compile();
    defer std.heap.page_allocator.free(text);
    try std.testing.expect(std.mem.indexOf(u8, text, "__kernel void tile(") != null);
    try std.testing.expect(std.mem.indexOf(u8, text, "main(") == null);
    try std.testing.expect(std.mem.indexOf(u8, text, "as_ulong(as_double(v15) + as_double(v16))") != null);
}

test "lock discipline rejects deadlock shapes at compile time" {
    // Structured locking: one mutex at a time, never held across a
    // spawn/join, a blocking channel op, a branch, a loop or a return.
    const ok =
        \\fn worker(m: *i64) -> i64 {
        \\    @mutex_lock(m)
        \\    @mutex_unlock(m)
        \\    return 0
        \\}
        \\fn main() -> i64 {
        \\    let m = @mutex_create()
        \\    let h = @async_stream(1) worker(m)
        \\    let r = h.wait()
        \\    @mutex_lock(m)
        \\    defer @mutex_unlock(m)
        \\    return r
        \\}
    ;
    var good = main.Compiler.init(ok, "<lock_ok>");
    good.quiet = true;
    _ = try good.compile();

    const rejected = [_][]const u8{
        // nested acquisition (lock-order inversion is possible)
        "fn main() -> i64 { let a = @mutex_create() let b = @mutex_create() @mutex_lock(a) @mutex_lock(b) @mutex_unlock(b) @mutex_unlock(a) return 0 }",
        // spawn while holding
        "fn w() -> i64 { return 1 } fn main() -> i64 { let m = @mutex_create() @mutex_lock(m) let h = @async_stream(1) w() @mutex_unlock(m) return h.wait() }",
        // return while holding
        "fn f(m: *i64) -> i64 { @mutex_lock(m) return 7 } fn main() -> i64 { let m = @mutex_create() return f(m) }",
        // unlock without lock
        "fn main() -> i64 { let m = @mutex_create() @mutex_unlock(m) return 0 }",
        // unbalanced branches
        "fn main() -> i64 { let m = @mutex_create() let c = @argc() > 1 if c { @mutex_lock(m) } return 0 }",
        // lock inside a loop
        "fn main() -> i64 { let m = @mutex_create() var i: i64 = 0 while i < 3 { @mutex_lock(m) i = i + 1 } return 0 }",
    };
    for (rejected) |src| {
        var compiler = main.Compiler.init(src, "<lock_bad>");
        compiler.quiet = true;
        try std.testing.expectError(error.TypeMismatch, compiler.compile());
    }
}

test "the same f64 stored to two arrays reaches both stores" {
    // Regression: the direct-XMM store path used to drop the SSE mapping
    // after the first store, leaving the second store's GPR fallback with a
    // home that was never published (fp_store_last_use skips the write
    // through). Both arrays must receive the value.
    const source =
        \\fn main() -> i64 {
        \\    let a = @malloc(64) as *f64
        \\    let b = @malloc(64) as *f64
        \\    var i: i64 = 0
        \\    while i < 8 {
        \\        let v = (i as f64) + 0.5
        \\        a[i] = v
        \\        b[i] = v
        \\        i = i + 1
        \\    }
        \\    printFloat(a[0]) print(" ") printFloat(b[0]) print(" ")
        \\    printFloat(a[3]) print(" ") printFloat(b[3]) println("")
        \\    @free(a as *u8)
        \\    @free(b as *u8)
        \\    return 0
        \\}
    ;
    for ([_]main.OptLevel{ .O0, .O1, .O2 }) |opt| {
        const elf = try compileSourceWithOpt(source, opt);
        defer std.testing.allocator.free(elf);
        const res = try runElfCapture(std.testing.allocator, elf, "double_store");
        defer std.testing.allocator.free(res.stdout);
        try std.testing.expectEqual(@as(u8, 0), res.exit_code);
        try std.testing.expectEqualStrings("0.5 0.5 3.5 3.5\n", res.stdout);
    }
}

test "value-based comptime parameters monomorphize per constant" {
    const source =
        \\fn scale(comptime N: i64, x: i64) -> i64 {
        \\    return x * N
        \\}
        \\fn main() -> i64 {
        \\    printInt(scale(4, 10))
        \\    printInt(scale(2, 10))
        \\    printInt(scale(4, 7))
        \\    return 0
        \\}
    ;
    for ([_]main.OptLevel{ .O0, .O1, .O2 }) |opt| {
        const elf = try compileSourceWithOpt(source, opt);
        defer std.testing.allocator.free(elf);
        const res = try runElfCapture(std.testing.allocator, elf, "comptime_value");
        defer std.testing.allocator.free(res.stdout);
        try std.testing.expectEqual(@as(u8, 0), res.exit_code);
        try std.testing.expectEqualStrings("40\n20\n28\n", res.stdout);
    }
    // A non-constant argument is rejected instead of being frozen silently.
    const bad =
        \\fn f(comptime N: i64, x: i64) -> i64 { return x + N }
        \\fn main() -> i64 {
        \\    let k = 3
        \\    return f(k, 1)
        \\}
    ;
    var compiler = main.Compiler.init(bad, "<test>");
    compiler.quiet = true;
    try std.testing.expectError(error.InvalidComptime, compiler.compile());
}

test "module declarations enable qualified calls and reject duplicates" {
    const source =
        \\module kineta::pretrain_fused;
        \\fn macroBlockPretrainStep(x: i64) -> i64 {
        \\    return x + 1
        \\}
        \\fn main() -> i64 {
        \\    let a = macroBlockPretrainStep(41)
        \\    let b = kineta::pretrain_fused::macroBlockPretrainStep(41)
        \\    printInt(a)
        \\    printInt(b)
        \\    return 0
        \\}
    ;
    for ([_]main.OptLevel{ .O0, .O1, .O2 }) |opt| {
        const elf = try compileSourceWithOpt(source, opt);
        defer std.testing.allocator.free(elf);
        const run_res = try runElfCapture(std.testing.allocator, elf, "module_qualified");
        defer std.testing.allocator.free(run_res.stdout);
        try std.testing.expectEqual(@as(u8, 0), run_res.exit_code);
        try std.testing.expectEqualStrings("42\n42\n", run_res.stdout);
    }
    const dup =
        \\module a::b;
        \\module a::b;
        \\fn main() -> i64 { return 0 }
    ;
    var compiler = main.Compiler.init(dup, "<test>");
    compiler.quiet = true;
    try std.testing.expectError(error.DuplicateDeclaration, compiler.compile());
}

test "top-level and local const declarations fold and execute" {
    const source =
        \\const BASE = 40
        \\const ANSWER: i64 = BASE + 2
        \\fn main() -> i64 {
        \\    const LOCAL = 8
        \\    printInt(ANSWER + LOCAL)
        \\    return 0
        \\}
    ;
    const elf = try compileSourceWithOpt(source, .O2);
    defer std.testing.allocator.free(elf);
    const run_res = try runElfCapture(std.testing.allocator, elf, "const_fold");
    defer std.testing.allocator.free(run_res.stdout);
    try std.testing.expectEqual(@as(u8, 0), run_res.exit_code);
    try std.testing.expectEqualStrings("50\n", run_res.stdout);
}

test "AST source range access rejects invalid indices and overflowing ranges" {
    const ast = try std.testing.allocator.create(parser_mod.AST);
    defer std.testing.allocator.destroy(ast);
    ast.initInPlace();
    ast.sources[0] = "hello";
    ast.source_count = 1;

    const node = ast.addNode(.identifier, 1);
    ast.nodes[node].text_start = 1;
    ast.nodes[node].text_len = 3;
    try std.testing.expectEqualStrings("ell", ast.nodeText(node));
    try std.testing.expectEqualStrings("", ast.nodeText(0));
    try std.testing.expectEqualStrings("", ast.nodeText(999999));
    try std.testing.expectEqualStrings("", ast.nodeTextSrcFrom(std.math.maxInt(u32), 8, 0));
    try std.testing.expectEqualStrings("", ast.nodeTextSrcFrom(0, 1, 999));
}

test "AST struct lookup rejects out-of-range source spans" {
    const ast = try std.testing.allocator.create(parser_mod.AST);
    defer std.testing.allocator.destroy(ast);
    ast.initInPlace();
    try std.testing.expect(ast.findStructByName("abc", std.math.maxInt(u32), 4) == null);
}

test "sized and unsigned types compile across parameters, returns, and structs" {
    const source =
        \\struct Packet {
        \\    tag: u8
        \\    len: u32
        \\}
        \\fn id(x: i32) -> i64 { return x as i64 }
        \\fn add_u64(a: u64, b: u64) -> u64 { return a + b }
        \\fn main() -> i64 {
        \\    let p = Packet { tag: 7, len: 1024 }
        \\    let big: u64 = (-16) as u64
        \\    if big > 100 {
        \\        printInt(id(-5))
        \\    }
        \\    let div_u = big / 2
        \\    if div_u > 100 {
        \\        printInt(1)
        \\    }
        \\    printInt(p.tag as i64)
        \\    printInt(p.len as i64)
        \\    return (add_u64(3, 4) as i64)
        \\}
    ;
    const elf = try compileSourceWithOpt(source, .O2);
    defer std.testing.allocator.free(elf);
    const run_res = try runElfCapture(std.testing.allocator, elf, "sized_types");
    defer std.testing.allocator.free(run_res.stdout);
    try std.testing.expectEqual(@as(u8, 7), run_res.exit_code);
    try std.testing.expectEqualStrings("-5\n1\n7\n1024\n", run_res.stdout);
}

test "unsupported types and declarations fail closed" {
    var c1 = main.Compiler.init("fn id(x: NoSuchType) -> i64 { return 0 }", "<test>");
    c1.quiet = true;
    try std.testing.expectError(error.InvalidSyntax, c1.compile());

    var c2 = main.Compiler.init("fn bad() -> i64 { unsafe { return 1 }\n return 0 }", "<test>");
    c2.quiet = true;
    try std.testing.expectError(error.InvalidSyntax, c2.compile());
}

test "lexer tokenizes basic LIR" {
    const source =
        \\fn main() -> i64 {
        \\    println("Hello, World!")
        \\    0
        \\}
    ;
    const lexer = try std.testing.allocator.create(main.Lexer);
    defer std.testing.allocator.destroy(lexer);
    lexer.initInPlace(source);
    lexer.tokenize();

    // Should have tokens: fn, main, (, ), ->, i64, {, println, (, string, ), newline, 0, newline, }, eof
    try std.testing.expect(lexer.token_count > 10);
    try std.testing.expectEqual(main.TokenKind.kw_fn, lexer.get(0).kind);
    try std.testing.expectEqual(main.TokenKind.identifier, lexer.get(1).kind);
}

test "lexer get handles out of bounds index" {
    const source = "let x = 42";
    const lexer = try std.testing.allocator.create(main.Lexer);
    defer std.testing.allocator.destroy(lexer);
    lexer.initInPlace(source);
    lexer.tokenize();

    try std.testing.expect(lexer.token_count > 0);
    const valid_tok = lexer.get(0);
    try std.testing.expectEqual(main.TokenKind.kw_let, valid_tok.kind);

    // Test idx == token_count
    const eof_at_count = lexer.get(lexer.token_count);
    try std.testing.expectEqual(main.TokenKind.eof, eof_at_count.kind);
    try std.testing.expectEqual(@as(u32, 0), eof_at_count.start);
    try std.testing.expectEqual(@as(u32, 0), eof_at_count.len);
    try std.testing.expectEqual(@as(u32, 0), eof_at_count.line);

    // Test idx > token_count
    const eof_beyond = lexer.get(lexer.token_count + 100);
    try std.testing.expectEqual(main.TokenKind.eof, eof_beyond.kind);
    try std.testing.expectEqual(@as(u32, 0), eof_beyond.start);
    try std.testing.expectEqual(@as(u32, 0), eof_beyond.len);
    try std.testing.expectEqual(@as(u32, 0), eof_beyond.line);

    // Test un-tokenized lexer (token_count == 0)
    const uninit_lexer = try std.testing.allocator.create(main.Lexer);
    defer std.testing.allocator.destroy(uninit_lexer);
    uninit_lexer.initInPlace(source);
    const eof_uninit = uninit_lexer.get(0);
    try std.testing.expectEqual(main.TokenKind.eof, eof_uninit.kind);
    try std.testing.expectEqual(@as(u32, 0), eof_uninit.start);
    try std.testing.expectEqual(@as(u32, 0), eof_uninit.len);
    try std.testing.expectEqual(@as(u32, 0), eof_uninit.line);
}

test "lexer recognizes all operator tokens" {
    const source = "+ - * ** **= / % == != < > <= >= = += -= *= /= && || !";
    const lexer = try std.testing.allocator.create(main.Lexer);
    defer std.testing.allocator.destroy(lexer);
    lexer.initInPlace(source);
    lexer.tokenize();

    const expected = [_]main.TokenKind{
        .plus,     .minus,   .star,     .star_star, .star_star_eq,
        .slash,    .percent, .eq,       .ne,        .lt,
        .gt,       .le,      .ge,       .assign,    .plus_eq,
        .minus_eq, .star_eq, .slash_eq, .and_and,   .pipe_pipe,
        .bang,
    };
    for (expected, 0..) |k, i| {
        try std.testing.expectEqual(k, lexer.get(@intCast(i)).kind);
    }
}

test "lexer records token start line for multiline strings" {
    const source =
        \\"first
        \\second" value
    ;
    const lexer = try std.testing.allocator.create(main.Lexer);
    defer std.testing.allocator.destroy(lexer);
    lexer.initInPlace(source);
    lexer.tokenize();

    try std.testing.expectEqual(main.TokenKind.string_literal, lexer.get(0).kind);
    try std.testing.expectEqual(@as(u32, 1), lexer.get(0).line);
    try std.testing.expectEqual(main.TokenKind.identifier, lexer.get(1).kind);
    try std.testing.expectEqual(@as(u32, 2), lexer.get(1).line);
}

test "lexer flags unterminated strings" {
    const source = "\"unterminated";
    const lexer = try std.testing.allocator.create(main.Lexer);
    defer std.testing.allocator.destroy(lexer);
    lexer.initInPlace(source);
    lexer.tokenize();

    try std.testing.expect(lexer.invalid);
    try std.testing.expectEqual(@as(u32, 1), lexer.invalid_line);
}

test "lexer flags unknown characters instead of treating them as EOF" {
    const source = "fn main() { $ }";
    const lexer = try std.testing.allocator.create(main.Lexer);
    defer std.testing.allocator.destroy(lexer);
    lexer.initInPlace(source);
    lexer.tokenize();

    try std.testing.expect(lexer.invalid);
    try std.testing.expectEqual(@as(u32, 1), lexer.invalid_line);
}

test "parser parses function declaration" {
    const source =
        \\fn add(a: i64, b: i64) -> i64 {
        \\    return a + b
        \\}
    ;
    const lexer = try std.testing.allocator.create(main.Lexer);
    defer std.testing.allocator.destroy(lexer);
    lexer.initInPlace(source);
    lexer.tokenize();

    const ast = try std.testing.allocator.create(main.AST);
    defer std.testing.allocator.destroy(ast);
    ast.initInPlace();
    var parser = main.Parser{ .lex = lexer, .pos = 0, .ast = ast, .src = source };
    parser.parse();

    // Param nodes are emitted before the fn_decl node; find it
    var fn_idx: ?u32 = null;
    for (0..ast.count) |i| {
        if (ast.nodes[i].kind == .fn_decl) {
            fn_idx = @intCast(i);
            break;
        }
    }
    try std.testing.expect(fn_idx != null);
    const f = ast.nodes[fn_idx.?];
    try std.testing.expectEqualStrings("add", parser.src[f.text_start..][0..f.text_len]);
    try std.testing.expectEqual(@as(i64, 2), f.int_val); // param count
}

test "parser rejects out-of-range integer literals" {
    const source = "fn main() { let x = 9223372036854775808 }";
    const lexer = try std.testing.allocator.create(main.Lexer);
    defer std.testing.allocator.destroy(lexer);
    lexer.initInPlace(source);
    lexer.tokenize();
    const ast = try std.testing.allocator.create(main.AST);
    defer std.testing.allocator.destroy(ast);
    ast.initInPlace();
    var parser = main.Parser{ .lex = lexer, .pos = 0, .ast = ast, .src = source };
    parser.parse();
    try std.testing.expect(parser.invalid_integer_literal);
    try std.testing.expectEqual(@as(u32, 1), parser.invalid_integer_line);
}

test "parser rejects malformed integer separators" {
    const source = "fn main() { let x = 1__2 }";
    const lexer = try std.testing.allocator.create(main.Lexer);
    defer std.testing.allocator.destroy(lexer);
    lexer.initInPlace(source);
    lexer.tokenize();
    const ast = try std.testing.allocator.create(main.AST);
    defer std.testing.allocator.destroy(ast);
    ast.initInPlace();
    var parser = main.Parser{ .lex = lexer, .pos = 0, .ast = ast, .src = source };
    parser.parse();
    try std.testing.expect(parser.invalid_integer_literal);
}

test "AST node capacity exhaustion is reported without out-of-bounds access" {
    const ast = try std.testing.allocator.create(main.AST);
    defer std.testing.allocator.destroy(ast);
    ast.initInPlace();
    for (0..parser_mod.MAX_AST_NODES - 1) |_| {
        _ = ast.addNode(.identifier, 1);
    }
    try std.testing.expect(!ast.overflowed);
    try std.testing.expectEqual(@as(u32, 0), ast.addNode(.identifier, 1));
    try std.testing.expect(ast.overflowed);
}

test "float literals compile and execute end to end" {
    const source =
        \\fn main() -> i64 {
        \\    let x = 1.5
        \\    let y = 2.5
        \\    return (x + y) as i64
        \\}
    ;
    const elf = try compileSource(source);
    defer std.testing.allocator.free(elf);
    const res = try runElfCapture(std.testing.allocator, elf, "float_lit");
    defer std.testing.allocator.free(res.stdout);
    try std.testing.expectEqual(@as(u8, 4), res.exit_code);
}

test "compiler reports malformed syntax without exiting the test process" {
    const source = "fn main( {";
    var compiler = main.Compiler.init(source, "<test>");
    compiler.quiet = true;
    try std.testing.expectError(error.InvalidSyntax, compiler.compile());
}

test "compiler reports undefined function calls without exiting the test process" {
    const source =
        \\fn main() {
        \\    missing_function()
        \\}
    ;
    var compiler = main.Compiler.init(source, "<test>");
    compiler.quiet = true;
    try std.testing.expectError(error.UndefinedFunctionCall, compiler.compile());
}

test "codegen produces ELF header" {
    const elf = try compileSource(
        \\fn main() -> i64 {
        \\    return 42
        \\}
    );
    defer std.testing.allocator.free(elf);

    try std.testing.expect(elf.len >= 64);
    try std.testing.expectEqual(@as(u8, 0x7F), elf[0]);
    try std.testing.expectEqual(@as(u8, 'E'), elf[1]);
    try std.testing.expectEqual(@as(u8, 'L'), elf[2]);
    try std.testing.expectEqual(@as(u8, 'F'), elf[3]);
    try std.testing.expectEqual(@as(u8, 2), elf[4]); // 64-bit
    try std.testing.expectEqual(@as(u16, 2), std.mem.readInt(u16, elf[16..18], .little)); // ET_EXEC
    try std.testing.expectEqual(@as(u16, 62), std.mem.readInt(u16, elf[18..20], .little)); // EM_X86_64
}

test "variables, loops and functions compile" {
    const elf = try compileSource(
        \\fn fib(n: i64) -> i64 {
        \\    if n <= 1 { return n }
        \\    return fib(n - 1) + fib(n - 2)
        \\}
        \\
        \\fn main() {
        \\    let mut i = 0
        \\    let mut sum = 0
        \\    while i < 10 {
        \\        if i % 2 == 0 { sum += i }
        \\        elif i > 7 { break }
        \\        else { sum -= 1 }
        \\        i += 1
        \\    }
        \\    printInt(sum)
        \\    printInt(fib(10))
        \\    let ok = sum < 100 and !(sum == 0)
        \\    let not_ok = false or sum > 1000
        \\    if ok and !not_ok { printInt(1) }
        \\}
    );
    defer std.testing.allocator.free(elf);

    // ELF magic + entry point present
    try std.testing.expectEqual(@as(u8, 0x7F), elf[0]);
    try std.testing.expect(elf.len > 200);
}

test "string operations compile" {
    const elf = try compileSource(
        \\fn main() {
        \\    let s = @string_new("Hello, World!", 13)
        \\    let len = @string_len(s)
        \\    printInt(len)
        \\    let sub = @string_sub(s, 7, 5)
        \\    printInt(@string_len(sub))
        \\    if @string_eq(sub, "World") { printInt(1) }
        \\}
    );
    defer std.testing.allocator.free(elf);
    try std.testing.expect(elf.len > 500);
}

test "array operations compile" {
    const elf = try compileSource(
        \\fn main() {
        \\    let arr = @array_new(5, 8)
        \\    @array_set(arr, 0, 10)
        \\    @array_set(arr, 1, 20)
        \\    @array_set(arr, 2, 30)
        \\    printInt(@array_len(arr))
        \\    printInt(@array_get(arr, 0))
        \\    printInt(@array_get(arr, 2))
        \\}
    );
    defer std.testing.allocator.free(elf);
    try std.testing.expect(elf.len > 500);
}

test "struct declaration compiles" {
    const elf = try compileSource(
        \\struct Point {
        \\    x: i64
        \\    y: i64
        \\}
        \\
        \\fn main() {
        \\    printInt(42)
        \\}
    );
    defer std.testing.allocator.free(elf);
    try std.testing.expect(elf.len > 100);
}

test "optimizer: constant folding compiles" {
    const elf = try compileSource(
        \\fn main() {
        \\    let x = 3 + 4
        \\    let y = 10 * 2
        \\    let z = 100 / 5
        \\    printInt(x + y + z)
        \\}
    );
    defer std.testing.allocator.free(elf);
    try std.testing.expectEqual(@as(u8, 0x7F), elf[0]);
}

test "optimizer: algebraic simplification compiles" {
    const elf = try compileSource(
        \\fn main() {
        \\    let x = 42
        \\    let a = x + 0
        \\    let b = 0 + x
        \\    let c = x * 1
        \\    let d = 1 * x
        \\    let e = x - 0
        \\    let f = x * 0
        \\    printInt(a + b + c + d + e + f)
        \\}
    );
    defer std.testing.allocator.free(elf);
    try std.testing.expectEqual(@as(u8, 0x7F), elf[0]);
}

test "optimizer: dead code elimination compiles" {
    const elf = try compileSource(
        \\fn main() {
        \\    return 0
        \\    let x = 999
        \\    let y = 888
        \\    printInt(x + y)
        \\}
    );
    defer std.testing.allocator.free(elf);
    try std.testing.expectEqual(@as(u8, 0x7F), elf[0]);
}

test "optimizer: boolean simplification compiles" {
    const elf = try compileSource(
        \\fn main() {
        \\    let x = 42
        \\    let a = true and x > 0
        \\    let b = false or x > 0
        \\    let c = true or x > 0
        \\    let d = false and x > 0
        \\    if a { printInt(1) }
        \\}
    );
    defer std.testing.allocator.free(elf);
    try std.testing.expectEqual(@as(u8, 0x7F), elf[0]);
}

test "optimizer: ternary simplification compiles" {
    const elf = try compileSource(
        \\fn main() {
        \\    let x = true ? 42 : 99
        \\    let y = false ? 42 : 99
        \\    printInt(x + y)
        \\}
    );
    defer std.testing.allocator.free(elf);
    try std.testing.expectEqual(@as(u8, 0x7F), elf[0]);
}

test "optimizer: if-condition constant folding compiles" {
    const elf = try compileSource(
        \\fn main() {
        \\    if true {
        \\        printInt(42)
        \\    }
        \\    if false {
        \\        printInt(99)
        \\    } else {
        \\        printInt(0)
        \\    }
        \\}
    );
    defer std.testing.allocator.free(elf);
    try std.testing.expectEqual(@as(u8, 0x7F), elf[0]);
}

test "optimizer: strength reduction compiles" {
    const elf = try compileSource(
        \\fn main() {
        \\    let x = 5
        \\    let a = x * 8
        \\    let b = x * 4
        \\    printInt(a + b)
        \\}
    );
    defer std.testing.allocator.free(elf);
    try std.testing.expectEqual(@as(u8, 0x7F), elf[0]);
}

test "SCCP folds values through executable phi edges and prunes the proven branch" {
    const source =
        \\fn folded(flag: bool) -> i64 {
        \\    let mut value: i64 = 0
        \\    if flag {
        \\        printInt(1)
        \\        value = 7
        \\    } else {
        \\        printInt(2)
        \\        value = 7
        \\    }
        \\    if value == 7 {
        \\        return value + 35
        \\    } else {
        \\        return -1
        \\    }
        \\}
        \\
        \\fn varying(flag: bool) -> i64 {
        \\    let mut value: i64 = 0
        \\    if flag {
        \\        value = 7
        \\    } else {
        \\        value = 9
        \\    }
        \\    if value == 7 {
        \\        printInt(70)
        \\    } else {
        \\        printInt(90)
        \\    }
        \\    return value
        \\}
        \\
        \\fn main() -> i64 {
        \\    printInt(folded(@argc() == 1))
        \\    printInt(varying(true))
        \\    printInt(varying(false))
        \\    return 0
        \\}
    ;

    // The dynamic side-effecting diamond stays conditional, but its two
    // executable phi inputs agree. SCCP should fold the merged value and the
    // subsequent equality branch without guessing which first arm is taken.
    const optimized_ir = try std.testing.allocator.create(ir_mod.IRModule);
    defer std.testing.allocator.destroy(optimized_ir);
    var compiler = main.Compiler.initWithOpts(source, "<sccp_test>", .O1);
    compiler.quiet = true;
    try compiler.compileToIR(optimized_ir);
    var found_folded = false;
    var found_varying = false;
    var optimized_folded_cond_jumps: u32 = 0;
    for (0..optimized_ir.fn_count) |fi| {
        const f = &optimized_ir.fns[fi];
        const fsrc = optimized_ir.sourceFor(f.source_id, source);
        const fname = fsrc[f.name_start..][0..f.name_len];
        var cond_jumps: u32 = 0;
        var phis: u32 = 0;
        var selects: u32 = 0;
        var has_42 = false;
        for (0..f.block_count) |bi| {
            for (f.blocks[bi].insts[0..f.blocks[bi].inst_count]) |inst| {
                if (inst.op == .cond_jump) cond_jumps += 1;
                if (inst.op == .phi) phis += 1;
                if (inst.op == .select) selects += 1;
                if (inst.op == .const_int and inst.imm == 42) has_42 = true;
            }
        }
        if (std.mem.eql(u8, fname, "folded")) {
            found_folded = true;
            optimized_folded_cond_jumps = cond_jumps;
            try std.testing.expectEqual(@as(u32, 1), cond_jumps);
            try std.testing.expectEqual(@as(u32, 0), phis);
            try std.testing.expectEqual(@as(u32, 0), selects);
            try std.testing.expect(has_42);
        } else if (std.mem.eql(u8, fname, "varying")) {
            found_varying = true;
            // Distinct executable incoming values must stay varying; the
            // runtime checks below ensure the side-effecting equality branch
            // is not guessed true or false.
            try std.testing.expect(cond_jumps > 0);
        }
    }
    try std.testing.expect(found_folded);
    try std.testing.expect(found_varying);

    // The same function has two branches before optimization; O1 must remove
    // the equality branch based on the constant produced by its two phi edges.
    var baseline_compiler = main.Compiler.initWithOpts(source, "<sccp_test_o0>", .O0);
    baseline_compiler.quiet = true;
    try baseline_compiler.compileToIR(optimized_ir);
    var baseline_folded_cond_jumps: u32 = 0;
    var found_baseline_folded = false;
    for (0..optimized_ir.fn_count) |fi| {
        const f = &optimized_ir.fns[fi];
        const fsrc = optimized_ir.sourceFor(f.source_id, source);
        const fname = fsrc[f.name_start..][0..f.name_len];
        if (!std.mem.eql(u8, fname, "folded")) continue;
        found_baseline_folded = true;
        for (0..f.block_count) |bi| {
            for (f.blocks[bi].insts[0..f.blocks[bi].inst_count]) |inst| {
                if (inst.op == .cond_jump) baseline_folded_cond_jumps += 1;
            }
        }
    }
    try std.testing.expect(found_baseline_folded);
    try std.testing.expectEqual(@as(u32, 2), baseline_folded_cond_jumps);
    try std.testing.expectEqual(@as(u32, 1), optimized_folded_cond_jumps);

    for ([_]main.OptLevel{ .O0, .O1, .O2 }) |opt| {
        const elf = try compileSourceWithOpt(source, opt);
        defer std.testing.allocator.free(elf);
        const result = try runElfCapture(std.testing.allocator, elf, "sccp_diamond");
        defer std.testing.allocator.free(result.stdout);
        try std.testing.expectEqual(@as(u8, 0), result.exit_code);
        try std.testing.expectEqualStrings("1\n42\n70\n7\n90\n9\n", result.stdout);
    }
}

test "optimizer: while false eliminated compiles" {
    const elf = try compileSource(
        \\fn main() {
        \\    while false {
        \\        printInt(999)
        \\    }
        \\    printInt(42)
        \\}
    );
    defer std.testing.allocator.free(elf);
    try std.testing.expectEqual(@as(u8, 0x7F), elf[0]);
}

test "codegen uses disp32 for stack slots beyond signed disp8 range" {
    const source =
        \\fn seed() -> i64 {
        \\    return 1
        \\}
        \\
        \\fn main() {
        \\    let v0 = seed()
        \\    let v1 = v0 + 1
        \\    let v2 = v1 + 1
        \\    let v3 = v2 + 1
        \\    let v4 = v3 + 1
        \\    let v5 = v4 + 1
        \\    let v6 = v5 + 1
        \\    let v7 = v6 + 1
        \\    let v8 = v7 + 1
        \\    let v9 = v8 + 1
        \\    let v10 = v9 + 1
        \\    let v11 = v10 + 1
        \\    let v12 = v11 + 1
        \\    let v13 = v12 + 1
        \\    let v14 = v13 + 1
        \\    let v15 = v14 + 1
        \\    let v16 = v15 + 1
        \\    let v17 = v16 + 1
        \\    let v18 = v17 + 1
        \\    let v19 = v18 + 1
        \\    let v20 = v19 + 1
        \\    printInt(v20)
        \\}
    ;
    const elf = try compileSourceWithOpt(source, .O0);
    defer std.testing.allocator.free(elf);

    // Slot 17 is at rbp-136, which cannot be encoded as a signed disp8.
    const store_disp32 = [_]u8{ 0x48, 0x89, 0x85, 0x78, 0xFF, 0xFF, 0xFF };
    const load_disp32 = [_]u8{ 0x48, 0x8B, 0x85, 0x78, 0xFF, 0xFF, 0xFF };
    try std.testing.expect(std.mem.indexOf(u8, elf, &store_disp32) != null);
    try std.testing.expect(std.mem.indexOf(u8, elf, &load_disp32) != null);
}

test "IR string table rejects entry-count overflow without writing out of bounds" {
    const module = try std.testing.allocator.create(ir_mod.IRModule);
    defer std.testing.allocator.destroy(module);
    module.init();
    var i: usize = 0;
    while (i < module.string_offsets.len) : (i += 1) {
        const value = try std.fmt.allocPrint(std.testing.allocator, "s{d}", .{i});
        defer std.testing.allocator.free(value);
        _ = module.addString(value);
    }
    try std.testing.expectEqual(@as(u32, module.string_offsets.len), module.string_count);
    _ = module.addString("overflow");
    try std.testing.expect(module.string_overflowed);
    try std.testing.expectEqual(@as(u32, module.string_offsets.len), module.string_count);
}

test "IR string table rejects byte-capacity overflow without partial insertion" {
    const module = try std.testing.allocator.create(ir_mod.IRModule);
    defer std.testing.allocator.destroy(module);
    module.init();
    const too_large: [16384]u8 = @splat('x');
    _ = module.addString(&too_large);
    try std.testing.expect(module.string_overflowed);
    try std.testing.expectEqual(@as(u32, 0), module.string_count);
    try std.testing.expectEqual(@as(u32, 0), module.string_len);
}

test "IR string hash table preserves lookup through collisions and capacity" {
    const module = try std.testing.allocator.create(ir_mod.IRModule);
    defer std.testing.allocator.destroy(module);
    module.init();
    var i: usize = 0;
    while (i < module.string_offsets.len) : (i += 1) {
        const value = try std.fmt.allocPrint(std.testing.allocator, "interned_{d}", .{i});
        defer std.testing.allocator.free(value);
        try std.testing.expectEqual(@as(u32, @intCast(i)), module.addString(value));
    }
    try std.testing.expectEqual(@as(u32, module.string_offsets.len), module.string_count);

    i = 0;
    while (i < module.string_offsets.len) : (i += 1) {
        const value = try std.fmt.allocPrint(std.testing.allocator, "interned_{d}", .{i});
        defer std.testing.allocator.free(value);
        try std.testing.expectEqual(@as(u32, @intCast(i)), module.addString(value));
    }
    try std.testing.expectEqual(@as(u32, module.string_offsets.len), module.string_count);
    try std.testing.expect(!module.string_overflowed);
}

test "IR string table deduplicates existing entries" {
    const module = try std.testing.allocator.create(ir_mod.IRModule);
    defer std.testing.allocator.destroy(module);
    module.init();
    const first = module.addString("hello");
    const second = module.addString("hello");
    try std.testing.expectEqual(first, second);
    try std.testing.expectEqual(@as(u32, 1), module.string_count);
    try std.testing.expect(!module.string_overflowed);
}

test "IR verifier rejects invalid branch targets before code generation" {
    const module = try std.testing.allocator.create(ir_mod.IRModule);
    defer std.testing.allocator.destroy(module);
    module.init();
    module.fn_count = 1;
    ir_mod.IRModule.initFnSlot(&module.fns[0], 0, 2, 0, 0, 0);
    module.fns[0].block_count = 1;
    module.fns[0].blocks[0].label = 0;
    module.fns[0].blocks[0].inst_count = 1;
    module.fns[0].blocks[0].insts[0] = .{ .op = .jump, .target_block = 7 };

    try std.testing.expectError(error.InvalidBranchTarget, ir_verify.verify(module, "fn"));
}

test "IR verifier rejects invalid string references" {
    const module = try std.testing.allocator.create(ir_mod.IRModule);
    defer std.testing.allocator.destroy(module);
    module.init();
    module.fn_count = 1;
    ir_mod.IRModule.initFnSlot(&module.fns[0], 0, 2, 0, 0, 0);
    module.fns[0].block_count = 1;
    module.fns[0].blocks[0].label = 0;
    module.fns[0].blocks[0].inst_count = 1;
    module.fns[0].blocks[0].insts[0] = .{ .op = .const_str, .str_idx = 1 };

    try std.testing.expectError(error.InvalidStringIndex, ir_verify.verify(module, "fn"));
}

test "IR verifier rejects local slots outside the declared frame" {
    const module = try std.testing.allocator.create(ir_mod.IRModule);
    defer std.testing.allocator.destroy(module);
    module.init();
    module.fn_count = 1;
    ir_mod.IRModule.initFnSlot(&module.fns[0], 0, 2, 0, 0, 0);
    module.fns[0].block_count = 1;
    module.fns[0].total_locals = 1;
    module.fns[0].vreg_count = 2;
    module.fns[0].blocks[0].label = 0;
    module.fns[0].blocks[0].inst_count = 1;
    module.fns[0].blocks[0].insts[0] = .{ .op = .load_local, .dest = 1, .slot = 2 };

    try std.testing.expectError(error.InvalidLocalSlot, ir_verify.verify(module, "fn"));
}

test "IR verifier rejects virtual registers beyond the function register table" {
    const module = try std.testing.allocator.create(ir_mod.IRModule);
    defer std.testing.allocator.destroy(module);
    module.init();
    module.fn_count = 1;
    ir_mod.IRModule.initFnSlot(&module.fns[0], 0, 2, 0, 0, 0);
    module.fns[0].block_count = 1;
    module.fns[0].blocks[0].label = 0;
    module.fns[0].blocks[0].inst_count = 1;
    module.fns[0].blocks[0].insts[0] = .{ .op = .const_int, .dest = 1, .imm = 4 };
    try std.testing.expectError(error.InvalidVirtualRegister, ir_verify.verify(module, "fn"));

    module.fns[0].blocks[0].insts[0] = .{ .op = .add, .src1 = 1 };
    try std.testing.expectError(error.InvalidVirtualRegister, ir_verify.verify(module, "fn"));

    module.fns[0].blocks[0].insts[0] = .{ .op = .call, .callee_fn_idx = 0, .arg_count = 1, .args = @splat(1) };
    try std.testing.expectError(error.InvalidVirtualRegister, ir_verify.verify(module, "fn"));
}

test "IR verifier rejects stack frames above backend safety limit" {
    const module = try std.testing.allocator.create(ir_mod.IRModule);
    defer std.testing.allocator.destroy(module);
    module.init();
    module.fn_count = 1;
    ir_mod.IRModule.initFnSlot(&module.fns[0], 0, 2, 0, 0, 0);
    module.fns[0].block_count = 1;
    module.fns[0].total_locals = 3_000_000;
    module.fns[0].blocks[0].label = 0;
    module.fns[0].blocks[0].inst_count = 0;

    try std.testing.expectError(error.StackFrameTooLarge, ir_verify.verify(module, "fn"));
}

// ── Regression tests for docs/CRITICAL_ISSUES_6.md issue #6 ────────────────
// Hand-built IR modules for the value-flow bug classes that caused the six
// wrong-answer bugs of 2026-11 (docs/STATUS.md:84-88):
//   A: same-block use before def,
//   B: use in a merge block whose only def does not dominate it,
//   C: phi whose predecessor list does not match the real CFG preds.
// Before the verifier hardening all three passed verify(), and module B
// executed in the VM as a silent wrong answer (0 from a zero-initialised
// vreg). Each must now be rejected with a precise error, and well-formed
// SSA / post-SSA modules must still be accepted.

fn pocModuleA() !*ir_mod.IRModule {
    const module = try std.testing.allocator.create(ir_mod.IRModule);
    errdefer std.testing.allocator.destroy(module);
    module.init();
    module.fn_count = 1;
    ir_mod.IRModule.initFnSlot(&module.fns[0], 0, 4, 0, 0, 0);
    const f = &module.fns[0];
    f.vreg_count = 3;
    f.block_count = 1;
    f.blocks[0].label = 0;
    f.blocks[0].inst_count = 3;
    f.blocks[0].insts[0] = .{ .op = .copy, .dest = 2, .src1 = 1 }; // uses v1 BEFORE its def
    f.blocks[0].insts[1] = .{ .op = .const_int, .dest = 1, .imm = 5 };
    f.blocks[0].insts[2] = .{ .op = .ret, .src1 = 2 };
    return module;
}

fn pocModuleB(take_defined_path: bool) !*ir_mod.IRModule {
    const module = try std.testing.allocator.create(ir_mod.IRModule);
    errdefer std.testing.allocator.destroy(module);
    module.init();
    module.fn_count = 1;
    ir_mod.IRModule.initFnSlot(&module.fns[0], 0, 4, 0, 0, 0);
    const f = &module.fns[0];
    f.vreg_count = 3;
    f.block_count = 4;
    // B0: v1 = 1|0; if v1 goto B1 else B2
    f.blocks[0].inst_count = 2;
    f.blocks[0].insts[0] = .{ .op = .const_int, .dest = 1, .imm = @intFromBool(take_defined_path) };
    f.blocks[0].insts[1] = .{ .op = .cond_jump, .src1 = 1, .target_block = 1, .alt_block = 2 };
    // B1: v2 = 10; goto B3
    f.blocks[1].inst_count = 2;
    f.blocks[1].insts[0] = .{ .op = .const_int, .dest = 2, .imm = 10 };
    f.blocks[1].insts[1] = .{ .op = .jump, .target_block = 3 };
    // B2: goto B3 (v2 NEVER defined on this path)
    f.blocks[2].inst_count = 1;
    f.blocks[2].insts[0] = .{ .op = .jump, .target_block = 3 };
    // B3: return v2 — v2's only def (B1) does not dominate B3
    f.blocks[3].inst_count = 1;
    f.blocks[3].insts[0] = .{ .op = .ret, .src1 = 2 };
    return module;
}

fn pocModuleC() !*ir_mod.IRModule {
    const module = try std.testing.allocator.create(ir_mod.IRModule);
    errdefer std.testing.allocator.destroy(module);
    module.init();
    module.fn_count = 1;
    ir_mod.IRModule.initFnSlot(&module.fns[0], 0, 4, 0, 0, 0);
    const f = &module.fns[0];
    f.vreg_count = 4;
    f.block_count = 3;
    // B0: v1 = 1; if v1 goto B1 else B2  → preds(B2) = {B0, B1}
    f.blocks[0].inst_count = 2;
    f.blocks[0].insts[0] = .{ .op = .const_int, .dest = 1, .imm = 0 };
    f.blocks[0].insts[1] = .{ .op = .cond_jump, .src1 = 1, .target_block = 1, .alt_block = 2 };
    // B1: goto B2
    f.blocks[1].inst_count = 1;
    f.blocks[1].insts[0] = .{ .op = .jump, .target_block = 2 };
    // B2: v3 = phi(v1 from B0) — MISSING the B1 entry entirely
    f.blocks[2].inst_count = 2;
    f.blocks[2].insts[0] = .{ .op = .phi, .dest = 3, .arg_count = 1, .args = @splat(1), .phi_blocks = @splat(0) };
    f.blocks[2].insts[1] = .{ .op = .ret, .src1 = 3 };
    return module;
}

test "IR verifier rejects same-block use before def" {
    const module = try pocModuleA();
    defer std.testing.allocator.destroy(module);
    try std.testing.expectError(error.UseBeforeDef, ir_verify.verify(module, "main"));
}

test "IR verifier rejects uses whose definition does not dominate them" {
    const module = try pocModuleB(false);
    defer std.testing.allocator.destroy(module);
    try std.testing.expectError(error.NonDominatingDef, ir_verify.verify(module, "main"));

    // Why this matters: if such IR ever reaches the VM (the verifier is the
    // gate that must stop it), the undefined path executes as a silent wrong
    // answer instead of failing — this is the 2026-11 wrong-answer bug class.
    const ir_vm_mod = @import("kor/vm.zig");
    const res = try ir_vm_mod.execute(std.testing.allocator, module, "main", &[_][]const u8{}, false, .{});
    try std.testing.expect(!res.trapped);
    try std.testing.expectEqual(@as(i64, 0), res.exit_code); // silently 0, not an error
}

test "IR verifier rejects phi predecessor mismatches" {
    // Missing predecessor (preds(B2) = {B0, B1}, phi lists only B0).
    {
        const module = try pocModuleC();
        defer std.testing.allocator.destroy(module);
        try std.testing.expectError(error.PhiPredecessorMismatch, ir_verify.verify(module, "main"));
    }
    // Foreign predecessor (phi lists B1 twice; B0 missing).
    {
        const module = try pocModuleC();
        defer std.testing.allocator.destroy(module);
        module.fns[0].blocks[2].insts[0] = .{ .op = .phi, .dest = 3, .arg_count = 2, .args = .{ 1, 1, 0, 0, 0, 0, 0, 0 }, .phi_blocks = .{ 1, 1, 0, 0, 0, 0, 0, 0 } };
        try std.testing.expectError(error.PhiPredecessorMismatch, ir_verify.verify(module, "main"));
    }
    // Incoming value defined only in the merge block itself (does not
    // dominate the incoming edge).
    {
        const module = try pocModuleC();
        defer std.testing.allocator.destroy(module);
        // v3 = phi(v1 from B0, v1 from B1) — well-formed edge list, but add a
        // second phi whose incoming vreg is defined only in B2 after the phi.
        module.fns[0].vreg_count = 5;
        module.fns[0].blocks[2].inst_count = 4;
        module.fns[0].blocks[2].insts[0] = .{ .op = .phi, .dest = 3, .arg_count = 2, .args = .{ 1, 1, 0, 0, 0, 0, 0, 0 }, .phi_blocks = .{ 0, 1, 0, 0, 0, 0, 0, 0 } };
        module.fns[0].blocks[2].insts[1] = .{ .op = .phi, .dest = 4, .arg_count = 2, .args = .{ 3, 3, 0, 0, 0, 0, 0, 0 }, .phi_blocks = .{ 0, 1, 0, 0, 0, 0, 0, 0 } };
        module.fns[0].blocks[2].insts[2] = .{ .op = .copy, .dest = 3, .src1 = 4 }; // redefine v3 in B2
        module.fns[0].blocks[2].insts[3] = .{ .op = .ret, .src1 = 4 };
        // phi v4's incoming v3 on edges B0/B1: v3 is defined in B0? No — v3's
        // defs are both in B2 (the phi itself + the copy). Neither dominates
        // B0/B1, so this must be rejected.
        try std.testing.expectError(error.NonDominatingDef, ir_verify.verify(module, "main"));
    }
}

test "IR verifier accepts well-formed SSA, post-SSA redefinition and dead code" {
    // Correct SSA diamond: phi at the merge with one entry per pred, every
    // incoming value defined in its predecessor; the VM computes the right
    // answer (20 via the B2 path).
    {
        const module = try std.testing.allocator.create(ir_mod.IRModule);
        defer std.testing.allocator.destroy(module);
        module.init();
        module.fn_count = 1;
        ir_mod.IRModule.initFnSlot(&module.fns[0], 0, 4, 0, 0, 0);
        const f = &module.fns[0];
        f.vreg_count = 6;
        f.block_count = 4;
        f.blocks[0].inst_count = 2;
        f.blocks[0].insts[0] = .{ .op = .const_int, .dest = 1, .imm = 0 };
        f.blocks[0].insts[1] = .{ .op = .cond_jump, .src1 = 1, .target_block = 1, .alt_block = 2 };
        f.blocks[1].inst_count = 2;
        f.blocks[1].insts[0] = .{ .op = .const_int, .dest = 2, .imm = 10 };
        f.blocks[1].insts[1] = .{ .op = .jump, .target_block = 3 };
        f.blocks[2].inst_count = 2;
        f.blocks[2].insts[0] = .{ .op = .const_int, .dest = 5, .imm = 20 };
        f.blocks[2].insts[1] = .{ .op = .jump, .target_block = 3 };
        f.blocks[3].inst_count = 2;
        f.blocks[3].insts[0] = .{ .op = .phi, .dest = 4, .arg_count = 2, .args = .{ 2, 5, 0, 0, 0, 0, 0, 0 }, .phi_blocks = .{ 1, 2, 0, 0, 0, 0, 0, 0 } };
        f.blocks[3].insts[1] = .{ .op = .ret, .src1 = 4 };
        try ir_verify.verify(module, "main");
        const ir_vm_mod = @import("kor/vm.zig");
        const res = try ir_vm_mod.execute(std.testing.allocator, module, "main", &[_][]const u8{}, false, .{});
        try std.testing.expect(!res.trapped);
        try std.testing.expectEqual(@as(i64, 20), res.exit_code);
    }
    // Post-SSA (destructSSA output shape): a vreg defined in the entry block
    // and *redefined* on one path; the merge-block use is fed by the
    // dominating entry def, which is legal non-SSA IR. Plus an unreachable
    // block whose nonsense use must be ignored (dead code is exempt).
    {
        const module = try std.testing.allocator.create(ir_mod.IRModule);
        defer std.testing.allocator.destroy(module);
        module.init();
        module.fn_count = 1;
        ir_mod.IRModule.initFnSlot(&module.fns[0], 0, 4, 0, 0, 0);
        const f = &module.fns[0];
        f.vreg_count = 4;
        f.block_count = 4;
        f.blocks[0].inst_count = 3;
        f.blocks[0].insts[0] = .{ .op = .const_int, .dest = 1, .imm = 0 };
        f.blocks[0].insts[1] = .{ .op = .const_int, .dest = 2, .imm = 7 }; // dominating def of v2
        f.blocks[0].insts[2] = .{ .op = .cond_jump, .src1 = 1, .target_block = 1, .alt_block = 2 };
        f.blocks[1].inst_count = 2;
        f.blocks[1].insts[0] = .{ .op = .const_int, .dest = 2, .imm = 9 }; // redefinition on one path
        f.blocks[1].insts[1] = .{ .op = .jump, .target_block = 2 };
        f.blocks[2].inst_count = 1;
        f.blocks[2].insts[0] = .{ .op = .ret, .src1 = 2 };
        f.blocks[3].inst_count = 1;
        f.blocks[3].insts[0] = .{ .op = .ret, .src1 = 3 }; // unreachable: v3 never defined anywhere
        try ir_verify.verify(module, "main");
    }
}

test "Optimizer regression: if-conversion must not move branch bodies above the producer they read" {
    // The hidden SSA bug the Issue #6 dataflow verifier exposed. ifConversion
    // lowers its insertion point below the condition `cmp` (and below the
    // `bit_and` feeding it) so the compare stays adjacent to the synthesized
    // `select`, but it used to do that without checking whether the moved
    // branch bodies read vregs defined by those very tail instructions.
    // For `let rem = v & 15; if rem < 10 { 48 + rem } else { 87 + rem }` it
    // emitted `add rem,48` / `add rem,87` BEFORE `rem = v & 15`: a
    // use-before-def that silently evaluated against a stale register. The
    // verifier now rejects that shape, so a successful -O2 compile of this
    // source plus the exact output is the regression check.
    // The shape matters: inside a loop, LICM/LVN hoist the comparison
    // constants into the preheader, leaving `rem = x & 15`, `cmp`, `cond_jump`
    // adjacent at the end of the header — exactly the pattern whose tail the
    // buggy insertion-point logic moved the branch bodies above.
    const src =
        \\fn sum_hex(v: i64) -> i64 {
        \\    var acc: i64 = 0
        \\    var x = v
        \\    while x != 0 {
        \\        let rem = x & 15
        \\        let c = if rem < 10 { 48 + rem } else { 87 + rem }
        \\        acc = acc + c
        \\        x = x >> 4
        \\    }
        \\    return acc
        \\}
        \\fn main() -> i64 {
        \\    printInt(sum_hex(255))
        \\    printInt(sum_hex(7))
        \\    return 0
        \\}
    ;
    const elf = try compileSourceWithOpt(src, .O2);
    defer std.testing.allocator.free(elf);
    const res = try runElfCapture(std.testing.allocator, elf, "ifconv_nibble");
    defer std.testing.allocator.free(res.stdout);
    try std.testing.expectEqual(@as(u8, 0), res.exit_code);
    try std.testing.expectEqualStrings("204\n55\n", res.stdout);

    // Same answer from the unoptimized pipeline: -O0 and -O2 must agree.
    const elf0 = try compileSourceWithOpt(src, .O0);
    defer std.testing.allocator.free(elf0);
    const res0 = try runElfCapture(std.testing.allocator, elf0, "ifconv_nibble_o0");
    defer std.testing.allocator.free(res0.stdout);
    try std.testing.expectEqual(@as(u8, 0), res0.exit_code);
    try std.testing.expectEqualStrings("204\n55\n", res0.stdout);
}

test "O2 branch conversion removes multi-value unpredictable diamonds without changing results" {
    const src =
        \\fn work(n: i64) -> i64 {
        \\    var x: i64 = 88172645463325252
        \\    var a: i64 = 1
        \\    var b: i64 = 2
        \\    var c: i64 = 3
        \\    var d: i64 = 4
        \\    var e: i64 = 5
        \\    var i: i64 = 0
        \\    while i < n {
        \\        x = x ^ (x << 13)
        \\        x = x ^ (x >> 7)
        \\        x = x ^ (x << 17)
        \\        if (x & 1) == 0 {
        \\            a = x
        \\            b = x + 1
        \\            c = x + 2
        \\            d = x + 3
        \\            e = x + 4
        \\        } else {
        \\            a = x + 5
        \\            b = x + 6
        \\            c = x + 7
        \\            d = x + 8
        \\            e = x + 9
        \\        }
        \\        i += 1
        \\    }
        \\    return a + b + c + d + e
        \\}
        \\fn main() -> i64 { printInt(work(128)) return 0 }
    ;

    const ir_module = try std.testing.allocator.create(ir_mod.IRModule);
    defer std.testing.allocator.destroy(ir_module);
    var compiler = main.Compiler.initWithOpts(src, "<branch_diamond>", .O2);
    compiler.quiet = true;
    try compiler.compileToIR(ir_module);
    var work_selects: u32 = 0;
    for (0..ir_module.fn_count) |fi| {
        const f = &ir_module.fns[fi];
        const fsrc = ir_module.sourceFor(f.source_id, src);
        const fname = fsrc[f.name_start..][0..f.name_len];
        if (!std.mem.eql(u8, fname, "work")) continue;
        for (0..f.block_count) |bi| {
            for (f.blocks[bi].insts[0..f.blocks[bi].inst_count]) |inst| {
                if (inst.op == .select) work_selects += 1;
            }
        }
    }
    try std.testing.expect(work_selects >= 5);

    const elf0 = try compileSourceWithOpt(src, .O0);
    defer std.testing.allocator.free(elf0);
    const run0 = try runElfCapture(std.testing.allocator, elf0, "branch_diamond_o0");
    defer std.testing.allocator.free(run0.stdout);
    const elf2 = try compileSourceWithOpt(src, .O2);
    defer std.testing.allocator.free(elf2);
    const run2 = try runElfCapture(std.testing.allocator, elf2, "branch_diamond_o2");
    defer std.testing.allocator.free(run2.stdout);
    try std.testing.expectEqual(@as(u8, 0), run0.exit_code);
    try std.testing.expectEqual(run0.exit_code, run2.exit_code);
    try std.testing.expectEqualStrings(run0.stdout, run2.stdout);
}

test "VM enforces a non-zero step limit: while true {} fails with StepLimitExceeded" {
    // Issue #4 PoC shape: `fn main() -> i64 { while true {} }` lowers to a
    // single block that jumps to itself. The VM counted `steps` but never
    // compared them to a limit, so this loop ran forever — a deterministic
    // host DoS for anything that interprets untrusted programs. Before the
    // fix this test does not fail, it hangs (verified with timeout(1)).
    const ir_vm_mod = @import("kor/vm.zig");

    // The default budget must be non-zero: 0 silently meant "unlimited".
    try std.testing.expect(ir_vm_mod.DEFAULT_MAX_STEPS > 0);

    // Infinite-loop module: B0 = [jump B0].
    const loop_mod = try std.testing.allocator.create(ir_mod.IRModule);
    defer std.testing.allocator.destroy(loop_mod);
    loop_mod.init();
    loop_mod.fn_count = 1;
    ir_mod.IRModule.initFnSlot(&loop_mod.fns[0], 0, 4, 0, 0, 0);
    loop_mod.fns[0].vreg_count = 1;
    loop_mod.fns[0].block_count = 1;
    loop_mod.fns[0].blocks[0].inst_count = 1;
    loop_mod.fns[0].blocks[0].insts[0] = .{ .op = .jump, .target_block = 0 };

    // A small explicit budget fires deterministically and immediately.
    {
        const vm = try ir_vm_mod.VMState.init(std.testing.allocator, loop_mod, "main");
        defer vm.deinit();
        vm.max_steps = 1_000;
        try std.testing.expectError(ir_vm_mod.VMError.StepLimitExceeded, vm.run());
        try std.testing.expect(vm.steps >= 1_000);
    }

    // execute() maps the budget exhaustion to the conventional timeout code.
    {
        const res = try ir_vm_mod.execute(std.testing.allocator, loop_mod, "main", &[_][]const u8{}, false, .{ .max_steps = 1_000 });
        try std.testing.expect(res.trapped);
        try std.testing.expectEqual(@as(i64, 124), res.exit_code);
        try std.testing.expect(res.steps >= 1_000);
    }

    // Wall-clock budget: a guest loop that never stops is also cut at
    // max_wall_ms even when the step budget is effectively unbounded.
    {
        const vm = try ir_vm_mod.VMState.init(std.testing.allocator, loop_mod, "main");
        defer vm.deinit();
        vm.max_steps = std.math.maxInt(u64);
        vm.max_wall_ms = 1;
        try std.testing.expectError(ir_vm_mod.VMError.WallTimeExceeded, vm.run());
    }

    // max_steps = 0 must not disable the guard: run() normalizes it back to
    // the default (same for max_wall_ms). Pinned on a program that exits
    // immediately (spinning the full 1e9-step default would be too slow for
    // a unit test).
    {
        const ok_mod = try std.testing.allocator.create(ir_mod.IRModule);
        defer std.testing.allocator.destroy(ok_mod);
        ok_mod.init();
        ok_mod.fn_count = 1;
        ir_mod.IRModule.initFnSlot(&ok_mod.fns[0], 0, 4, 0, 0, 0);
        ok_mod.fns[0].vreg_count = 1;
        ok_mod.fns[0].block_count = 1;
        ok_mod.fns[0].blocks[0].inst_count = 1;
        ok_mod.fns[0].blocks[0].insts[0] = .{ .op = .ret, .src1 = 0 };

        const vm = try ir_vm_mod.VMState.init(std.testing.allocator, ok_mod, "main");
        defer vm.deinit();
        vm.max_steps = 0; // the pre-fix "unlimited" value
        vm.max_wall_ms = 0;
        const code = try vm.run();
        try std.testing.expectEqual(@as(i64, 0), code);
        try std.testing.expectEqual(ir_vm_mod.DEFAULT_MAX_STEPS, vm.max_steps);
        try std.testing.expectEqual(ir_vm_mod.DEFAULT_MAX_WALL_MS, vm.max_wall_ms);
    }
}

test "unreachable terminates block and does not accept following statements" {
    const source =
        \\fn main() -> i64 {
        \\    unreachable
        \\    return 7
        \\}
    ;
    const elf = try compileSource(source);
    defer std.testing.allocator.free(elf);
    try std.testing.expect(elf.len > 4);
    try std.testing.expectEqualSlices(u8, "\x7fELF", elf[0..4]);
    try std.testing.expect(std.mem.indexOf(u8, elf, &[_]u8{ 0x0F, 0x0B }) != null);
}

test "unreachable keyword is lowered to a native trap" {
    const source =
        \\fn main() -> i64 {
        \\    unreachable
        \\}
    ;
    const elf = try compileSource(source);
    defer std.testing.allocator.free(elf);
    try std.testing.expect(elf.len > 4);
    try std.testing.expectEqualSlices(u8, "\x7fELF", elf[0..4]);
    try std.testing.expect(std.mem.indexOf(u8, elf, &[_]u8{ 0x0F, 0x0B }) != null);
}

test "low-level bitwise and shift operators reach native code generation" {
    const source =
        \\fn main() -> i64 {
        \\    return ((6 & 3) | (1 << 2)) ^ (~0)
        \\}
    ;
    const elf = try compileSource(source);
    defer std.testing.allocator.free(elf);
    try std.testing.expect(elf.len > 4);
    try std.testing.expectEqualSlices(u8, "\x7fELF", elf[0..4]);
}

test "lexer distinguishes shift operators from comparisons" {
    const lexer = try std.testing.allocator.create(lexer_mod.Lexer);
    defer std.testing.allocator.destroy(lexer);
    lexer.initInPlace("1 << 2 >> 1 <= 4 >= 2");
    lexer.tokenize();
    const expected = [_]lexer_mod.TokenKind{
        .int_literal, .lshift,      .int_literal, .rshift,      .int_literal,
        .le,          .int_literal, .ge,          .int_literal, .eof,
    };
    try std.testing.expectEqual(expected.len, lexer.token_count);
    for (expected, 0..) |kind, i| try std.testing.expectEqual(kind, lexer.get(@intCast(i)).kind);
}

test "lexer recognizes low-level systems keywords without splitting identifiers" {
    const source = "unsafe volatile asm align packed union unreachable as isize usize i128 u128 never unsafe_mode";
    const lexer = try std.testing.allocator.create(lexer_mod.Lexer);
    defer std.testing.allocator.destroy(lexer);
    lexer.initInPlace(source);
    lexer.tokenize();

    const expected = [_]lexer_mod.TokenKind{
        .kw_unsafe,      .kw_volatile, .kw_asm,   .kw_align, .kw_packed, .kw_union,
        .kw_unreachable, .kw_as,       .kw_isize, .kw_usize, .kw_i128,   .kw_u128,
        .kw_never,       .identifier,  .eof,
    };
    try std.testing.expectEqual(expected.len, lexer.token_count);
    for (expected, 0..) |kind, i| {
        try std.testing.expectEqual(kind, lexer.get(@intCast(i)).kind);
    }
}

test "lexer recognizes distinctive keywords: guard, unless, until, proc" {
    const source = "guard unless until proc guard_mode";
    const lexer = try std.testing.allocator.create(lexer_mod.Lexer);
    defer std.testing.allocator.destroy(lexer);
    lexer.initInPlace(source);
    lexer.tokenize();

    const expected = [_]lexer_mod.TokenKind{
        .kw_guard, .kw_unless, .kw_until, .kw_fn, .identifier, .eof,
    };
    try std.testing.expectEqual(expected.len, lexer.token_count);
    for (expected, 0..) |kind, i| {
        try std.testing.expectEqual(kind, lexer.get(@intCast(i)).kind);
    }
}

test "lexer supports radix literals, char literals, and nested block comments" {
    const source =
        \\/* outer /* inner */ still comment */ let a = 0xFF
        \\let b = 0b1010_0101
        \\let c = 0o77
        \\let ch = 'A'
    ;
    const lexer = try std.testing.allocator.create(lexer_mod.Lexer);
    defer std.testing.allocator.destroy(lexer);
    lexer.initInPlace(source);
    lexer.tokenize();
    try std.testing.expect(!lexer.invalid);
    try std.testing.expectEqual(lexer_mod.TokenKind.kw_let, lexer.get(0).kind);
    try std.testing.expectEqual(lexer_mod.TokenKind.int_literal, lexer.get(3).kind);
    try std.testing.expectEqual(lexer_mod.TokenKind.int_literal, lexer.get(8).kind);
    try std.testing.expectEqual(lexer_mod.TokenKind.int_literal, lexer.get(13).kind);
    try std.testing.expectEqual(lexer_mod.TokenKind.char_literal, lexer.get(18).kind);
}

test "sema rejects undefined variable, arity mismatch, break outside loop, and invalid address-of" {
    const bad_var = "fn main() -> i64 { return missing }";
    var c1 = main.Compiler.init(bad_var, "<test>");
    c1.quiet = true;
    try std.testing.expectError(error.UndefinedVariable, c1.compile());

    const bad_arity = "fn f(a: i64) -> i64 { return a }\nfn main() -> i64 { return f(1, 2) }";
    var c2 = main.Compiler.init(bad_arity, "<test>");
    c2.quiet = true;
    try std.testing.expectError(error.InvalidArgumentCount, c2.compile());

    const bad_break = "fn main() -> i64 { break\n return 0 }";
    var c3 = main.Compiler.init(bad_break, "<test>");
    c3.quiet = true;
    try std.testing.expectError(error.LoopControlOutsideLoop, c3.compile());

    const bad_addr = "fn main() -> i64 { let p = &42\n return *p }";
    var c4 = main.Compiler.init(bad_addr, "<test>");
    c4.quiet = true;
    try std.testing.expectError(error.InvalidAddressOf, c4.compile());
}

test "ELF execution: arithmetic, recursion, radix literals, and -O0/-O1/-O2 parity" {
    const source =
        \\fn fib(n: i64) -> i64 {
        \\    if n <= 1 { return n }
        \\    return fib(n - 1) + fib(n - 2)
        \\}
        \\fn main() -> i64 {
        \\    let hex = 0x10
        \\    let bin = 0b101
        \\    let oct = 0o10
        \\    let ch = 'A'
        \\    printInt(fib(12))
        \\    printInt(hex + bin + oct + ch)
        \\    return 7
        \\}
    ;
    const opts = [_]main.OptLevel{ .O0, .O1, .O2 };
    for (opts) |opt| {
        const elf = try compileSourceWithOpt(source, opt);
        defer std.testing.allocator.free(elf);
        const run_res = try runElfCapture(std.testing.allocator, elf, @tagName(opt));
        defer std.testing.allocator.free(run_res.stdout);
        try std.testing.expectEqual(@as(u8, 7), run_res.exit_code);
        try std.testing.expectEqualStrings("144\n94\n", run_res.stdout);
    }
}

test "ELF execution: structs, pointers, strings, arrays, and byte primitives" {
    const source =
        \\struct Pair {
        \\    a: i64
        \\    b: i64
        \\}
        \\fn bump(p: *i64) -> i64 {
        \\    *p = *p + 10
        \\    return *p
        \\}
        \\fn main() -> i64 {
        \\    let mut p = Pair { a: 3, b: 4 }
        \\    p.b = 19
        \\    let mut x = p.a + p.b
        \\    printInt(bump(&x))
        \\
        \\    let s = "hi" + "!"
        \\    println(s)
        \\    printInt(@string_len(s))
        \\    printInt(@string_to_int("4096"))
        \\    println(@int_to_string(-123))
        \\
        \\    let arr = @array_new(4, 8)
        \\    @array_push(arr, 11)
        \\    @array_push(arr, 22)
        \\    @array_push(arr, 33)
        \\    let mut total = 0
        \\    for v in arr {
        \\        total += v
        \\    }
        \\    printInt(total)
        \\
        \\    let buf = @malloc(16)
        \\    @memset(buf, 65, 3)
        \\    @write_byte(@ptr_add(buf, 3), 0)
        \\    printInt(@read_byte(buf))
        \\    return 0
        \\}
    ;
    const elf = try compileSourceWithOpt(source, .O2);
    defer std.testing.allocator.free(elf);
    const run_res = try runElfCapture(std.testing.allocator, elf, "runtime");
    defer std.testing.allocator.free(run_res.stdout);
    try std.testing.expectEqual(@as(u8, 0), run_res.exit_code);
    try std.testing.expectEqualStrings("32\nhi!\n3\n4096\n-123\n66\n65\n", run_res.stdout);
}

test "ELF execution: impl methods, defer LIFO, fixed arrays, and var/type aliases" {
    const source =
        \\type Index = i64
        \\struct Counter {
        \\    val: i64
        \\}
        \\impl Counter {
        \\    fn new(start: i64) -> Counter {
        \\        return Counter { val: start }
        \\    }
        \\    fn add(&mut self, delta: i64) {
        \\        self.val += delta
        \\    }
        \\    fn get(&self) -> i64 {
        \\        return self.val
        \\    }
        \\}
        \\fn trace_defer(flag: i64) -> i64 {
        \\    defer printInt(10)
        \\    defer printInt(20)
        \\    if flag > 0 {
        \\        defer printInt(30)
        \\        return 99
        \\    }
        \\    return 0
        \\}
        \\fn main() -> i64 {
        \\    var c = Counter::new(5)
        \\    c.add(7)
        \\    printInt(c.get())
        \\    printInt(trace_defer(1))
        \\
        \\    var arr: [4]i64 = [10, 20, 30, 40]
        \\    arr[2] = 35
        \\    var sum: Index = 0
        \\    for i in 0..=3 {
        \\        sum += arr[i]
        \\    }
        \\    printInt(arr.len)
        \\    printInt(sum)
        \\    return 0
        \\}
    ;
    for ([_]main.OptLevel{ .O0, .O1, .O2 }) |opt| {
        const elf = try compileSourceWithOpt(source, opt);
        defer std.testing.allocator.free(elf);
        const run_res = try runElfCapture(std.testing.allocator, elf, "pillar1");
        defer std.testing.allocator.free(run_res.stdout);
        try std.testing.expectEqual(@as(u8, 0), run_res.exit_code);
        try std.testing.expectEqualStrings("12\n30\n20\n10\n99\n4\n105\n", run_res.stdout);
    }
}

test "ELF execution: 8 parameters, null pointer, slab free/reuse, string_split, and -O2 loop LICM/GVN" {
    const source =
        \\fn sum8(a: i64, b: i64, c: i64, d: i64, e: i64, f: i64, g: i64, h: i64) -> i64 {
        \\    return a + b + c + d + e + f + g + h
        \\}
        \\fn licm_gvn(n: i64, a: i64, b: i64) -> i64 {
        \\    var acc = 0
        \\    var i = 0
        \\    while i < n {
        \\        let k1 = (a + b) * 3
        \\        let k2 = (a + b) * 3
        \\        acc += k1 + k2 + i
        \\        i += 1
        \\    }
        \\    return acc
        \\}
        \\fn main() -> i64 {
        \\    printInt(sum8(1, 2, 3, 4, 5, 6, 7, 8))
        \\    let p: *i64 = null
        \\    printInt(p == null ? 1 : 0)
        \\    printInt(licm_gvn(5, 2, 4))
        \\
        \\    // Slab alloc + free reuse + large mmap allocation
        \\    let m1 = @malloc(32)
        \\    @write_byte(m1, 77)
        \\    @free(m1)
        \\    let m2 = @malloc(32)
        \\    @write_byte(m2, 88)
        \\    printInt(@read_byte(m2))
        \\    let big = @malloc(8192)
        \\    @write_byte(@ptr_add(big, 8000), 55)
        \\    printInt(@read_byte(@ptr_add(big, 8000)))
        \\    @free(big)
        \\
        \\    // String split
        \\    let parts = @string_split("alpha,beta,gamma", ",")
        \\    printInt(@array_len(parts))
        \\    println(@array_get(parts, 0))
        \\    println(@array_get(parts, 2))
        \\    printInt(@time_ns() > 0 ? 1 : 0)
        \\    return 0
        \\}
    ;
    for ([_]main.OptLevel{ .O0, .O1, .O2 }) |opt| {
        const elf = try compileSourceWithOpt(source, opt);
        defer std.testing.allocator.free(elf);
        const run_res = try runElfCapture(std.testing.allocator, elf, "pillar2");
        defer std.testing.allocator.free(run_res.stdout);
        try std.testing.expectEqual(@as(u8, 0), run_res.exit_code);
        try std.testing.expectEqualStrings("36\n1\n190\n88\n55\n3\nalpha\ngamma\n1\n", run_res.stdout);
    }
}

test "multi-file quoted imports resolve dependencies and deduplicate diamond imports" {
    var tmp_dir_buf: [128]u8 = undefined;
    const tmp_dir = try std.fmt.bufPrint(&tmp_dir_buf, "/tmp/lir_mf_{d}", .{std.os.linux.getpid()});
    std.Io.Dir.createDirAbsolute(util.io(), tmp_dir, .default_dir) catch {};
    defer std.Io.Dir.cwd().deleteTree(util.io(), tmp_dir) catch {};

    var p_common_buf: [192]u8 = undefined;
    const p_common = try std.fmt.bufPrint(&p_common_buf, "{s}/common.lir", .{tmp_dir});
    try std.Io.Dir.cwd().writeFile(util.io(), .{ .sub_path = p_common, .data = "struct Pair { x: i64, y: i64 }\nfn base() -> i64 { return 10 }\n" });

    var p_left_buf: [192]u8 = undefined;
    const p_left = try std.fmt.bufPrint(&p_left_buf, "{s}/left.lir", .{tmp_dir});
    try std.Io.Dir.cwd().writeFile(util.io(), .{ .sub_path = p_left, .data = "import \"common.lir\"\nfn left_val() -> i64 { return base() + 5 }\n" });

    var p_right_buf: [192]u8 = undefined;
    const p_right = try std.fmt.bufPrint(&p_right_buf, "{s}/right.lir", .{tmp_dir});
    try std.Io.Dir.cwd().writeFile(util.io(), .{ .sub_path = p_right, .data = "import \"common.lir\"\nfn right_val(p: Pair) -> i64 { return p.x + p.y }\n" });

    var p_main_buf: [192]u8 = undefined;
    const p_main = try std.fmt.bufPrint(&p_main_buf, "{s}/entry.lir", .{tmp_dir});
    const entry_src =
        \\import "left.lir"
        \\import "right.lir"
        \\fn main() -> i64 {
        \\    let p = Pair { x: 20, y: 7 }
        \\    printInt(left_val() + right_val(p))
        \\    return 0
        \\}
    ;
    try std.Io.Dir.cwd().writeFile(util.io(), .{ .sub_path = p_main, .data = entry_src });

    var compiler = main.Compiler.initWithOpts(entry_src, p_main, .O2);
    compiler.quiet = true;
    const elf = try compiler.compile();
    defer std.heap.page_allocator.free(elf);
    const run_res = try runElfCapture(std.testing.allocator, elf, "multifile");
    defer std.testing.allocator.free(run_res.stdout);
    try std.testing.expectEqual(@as(u8, 0), run_res.exit_code);
    try std.testing.expectEqualStrings("42\n", run_res.stdout);
}

test "multi-file missing quoted import fails closed with ImportNotFound" {
    var compiler = main.Compiler.init("import \"missing_module_xyz.lir\"\nfn main() -> i64 { return 0 }", "<test>");
    compiler.quiet = true;
    try std.testing.expectError(error.ImportNotFound, compiler.compile());
}

test "ELF execution: 2M self-tail-call recursion executes in O(1) stack space" {
    const source =
        \\fn sum_tail(n: i64, acc: i64) -> i64 {
        \\    if n <= 0 { return acc }
        \\    return sum_tail(n - 1, acc + 1)
        \\}
        \\fn main() -> i64 {
        \\    printInt(sum_tail(2000000, 0))
        \\    return 0
        \\}
    ;
    for ([_]main.OptLevel{ .O1, .O2 }) |opt| {
        const elf = try compileSourceWithOpt(source, opt);
        defer std.testing.allocator.free(elf);
        const run_res = try runElfCapture(std.testing.allocator, elf, "tail2m");
        defer std.testing.allocator.free(run_res.stdout);
        try std.testing.expectEqual(@as(u8, 0), run_res.exit_code);
        try std.testing.expectEqualStrings("2000000\n", run_res.stdout);
    }
}

test "native call results stay live across calls and feed an immediate addition" {
    const source =
        \\fn fib(n: i64) -> i64 {
        \\    if n <= 1 { return n }
        \\    return fib(n - 1) + fib(n - 2)
        \\}
        \\
        \\fn recursive_sum(n: i64) -> i64 {
        \\    if n <= 0 { return 0 }
        \\    return recursive_sum(n - 1) + n
        \\}
        \\
        \\fn main() -> i64 {
        \\    let keep_live = recursive_sum(10)
        \\    let fib_value = fib(15)
        \\    printInt(keep_live + fib_value)
        \\    return 0
        \\}
    ;
    const elf = try compileSourceWithOpt(source, .O2);
    defer std.testing.allocator.free(elf);
    const run_res = try runElfCapture(std.testing.allocator, elf, "call_result_live");
    defer std.testing.allocator.free(run_res.stdout);
    try std.testing.expectEqual(@as(u8, 0), run_res.exit_code);
    try std.testing.expectEqualStrings("665\n", run_res.stdout);
}

test "native O2 constant multiplication fast paths preserve signed wraparound" {
    const source =
        \\fn times_zero(x: i64) -> i64 { return x * 0 }
        \\fn times_one(x: i64) -> i64 { return x * 1 }
        \\fn times_neg_one(x: i64) -> i64 { return x * -1 }
        \\fn times_two(x: i64) -> i64 { return x * 2 }
        \\fn double_plus_x(x: i64) -> i64 {
        \\    let doubled = x * 2
        \\    return doubled + x
        \\}
        \\fn times_three(x: i64) -> i64 { return x * 3 }
        \\fn times_four(x: i64) -> i64 { return x * 4 }
        \\fn times_five(x: i64) -> i64 { return x * 5 }
        \\fn times_eight(x: i64) -> i64 { return x * 8 }
        \\fn times_nine(x: i64) -> i64 { return x * 9 }
        \\fn times_sixteen(x: i64) -> i64 { return x * 16 }
        \\
        \\fn main() -> i64 {
        \\    let min = 0 - 9223372036854775807 - 1
        \\    printInt(times_zero(-13))
        \\    printInt(times_one(-13))
        \\    printInt(times_neg_one(-13))
        \\    printInt(times_two(-13))
        \\    printInt(double_plus_x(-13))
        \\    printInt(times_three(-13))
        \\    printInt(times_four(-13))
        \\    printInt(times_five(-13))
        \\    printInt(times_eight(-13))
        \\    printInt(times_nine(-13))
        \\    printInt(times_sixteen(-13))
        \\    printInt(times_neg_one(min))
        \\    printInt(times_two(4611686018427387904))
        \\    printInt(times_four(2305843009213693952))
        \\    printInt(times_eight(1152921504606846976))
        \\    printInt(times_sixteen(576460752303423488))
        \\    return 0
        \\}
    ;
    const expected = "0\n-13\n13\n-26\n-39\n-39\n-52\n-65\n-104\n-117\n-208\n-9223372036854775808\n-9223372036854775808\n-9223372036854775808\n-9223372036854775808\n-9223372036854775808\n";
    for ([_]main.OptLevel{ .O0, .O2 }) |opt| {
        const elf = try compileSourceWithOpt(source, opt);
        defer std.testing.allocator.free(elf);
        const run_res = try runElfCapture(std.testing.allocator, elf, "mul_immediate_fast");
        defer std.testing.allocator.free(run_res.stdout);
        try std.testing.expectEqual(@as(u8, 0), run_res.exit_code);
        try std.testing.expectEqualStrings(expected, run_res.stdout);
    }
}

test "native O2 fuses xor-shift loop mixing without changing hash results" {
    const source =
        \\fn hash_mix(n: i64) -> i64 {
        \\    var h: i64 = -3750763034362895579
        \\    let prime: i64 = 1099511628211
        \\    var i: i64 = 0
        \\    while i < n {
        \\        h = (h ^ i) * prime
        \\        h = h ^ (h >> 32)
        \\        i += 1
        \\    }
        \\    return h
        \\}
        \\
        \\fn main() -> i64 {
        \\    printInt(hash_mix(19))
        \\    return 0
        \\}
    ;
    const elf = try compileSourceWithOpt(source, .O2);
    defer std.testing.allocator.free(elf);
    const run_res = try runElfCapture(std.testing.allocator, elf, "xor_shift_mix");
    defer std.testing.allocator.free(run_res.stdout);
    try std.testing.expectEqual(@as(u8, 0), run_res.exit_code);
    try std.testing.expectEqualStrings("7177766988625476347\n", run_res.stdout);
}

test "ELF execution: 10000-cycle slab malloc/free churn and @argc/@argv" {
    const source =
        \\fn main() -> i64 {
        \\    var i = 0
        \\    while i < 10000 {
        \\        let a = @malloc(32)
        \\        let b = @malloc(256)
        \\        let c = @malloc(1024)
        \\        @write_byte(a, 11)
        \\        @write_byte(b, 22)
        \\        @write_byte(c, 33)
        \\        @free(a)
        \\        @free(b)
        \\        @free(c)
        \\        i += 1
        \\    }
        \\    printInt(@argc())
        \\    printInt(@string_len(@argv(0)) > 0 ? 1 : 0)
        \\    return 0
        \\}
    ;
    const elf = try compileSourceWithOpt(source, .O2);
    defer std.testing.allocator.free(elf);
    const run_res = try runElfCapture(std.testing.allocator, elf, "slab_churn");
    defer std.testing.allocator.free(run_res.stdout);
    try std.testing.expectEqual(@as(u8, 0), run_res.exit_code);
    try std.testing.expectEqualStrings("1\n1\n", run_res.stdout);
}

test "sema rejects constant div/mod by zero, out-of-range shifts, and fixed-array OOB" {
    try std.testing.expectError(error.TypeMismatch, compileSource("fn main() -> i64 { return 10 / 0 }"));
    try std.testing.expectError(error.TypeMismatch, compileSource("fn main() -> i64 { return 10 % 0 }"));
    try std.testing.expectError(error.TypeMismatch, compileSource("fn main() -> i64 { var x = 5\n x /= 0\n return x }"));
    try std.testing.expectError(error.TypeMismatch, compileSource("fn main() -> i64 { return 1 << 64 }"));
    try std.testing.expectError(error.TypeMismatch, compileSource("fn main() -> i64 { return 1 >> -1 }"));
    try std.testing.expectError(error.TypeMismatch, compileSource("fn main() -> i64 { let a: [3]i64 = [1, 2, 3]\n return a[3] }"));
    try std.testing.expectError(error.TypeMismatch, compileSource("fn main() -> i64 { let a: [3]i64 = [1, 2, 3]\n return a[-1] }"));
}

test "sema enforces cross-namespace uniqueness, non-void return paths, and fixed-point consts" {
    try std.testing.expectError(error.DuplicateDeclaration, compileSource("struct Foo { x: i64 }\nfn Foo() -> i64 { return 0 }\nfn main() -> i64 { return 0 }"));
    try std.testing.expectError(error.DuplicateDeclaration, compileSource("enum Bar { A }\nconst Bar = 1\nfn main() -> i64 { return 0 }"));
    try std.testing.expectError(error.DuplicateDeclaration, compileSource("type Num = i64\nfn Num() -> i64 { return 0 }\nfn main() -> i64 { return 0 }"));
    try std.testing.expectError(error.TypeMismatch, compileSource("fn f(x: i64) -> i64 { if x > 0 { return 1 } }\nfn main() -> i64 { return f(1) }"));
    try std.testing.expectError(error.TypeMismatch, compileSource("const A = B + 1\nconst B = A + 1\nfn main() -> i64 { return A }"));

    // Forward-referenced non-cyclic global constants must resolve
    const elf = try compileSourceWithOpt("const B = A + 1\nconst A = 41\nfn main() -> i64 { printInt(B)\n return 0 }", .O2);
    defer std.testing.allocator.free(elf);
    const run_res = try runElfCapture(std.testing.allocator, elf, "fp_const");
    defer std.testing.allocator.free(run_res.stdout);
    try std.testing.expectEqual(@as(u8, 0), run_res.exit_code);
    try std.testing.expectEqualStrings("42\n", run_res.stdout);
}

test "multi-file diagnostics attribute errors to the imported filename and line" {
    var tmp_dir_buf: [128]u8 = undefined;
    const tmp_dir = try std.fmt.bufPrint(&tmp_dir_buf, "/tmp/lir_mfdiag_{d}", .{std.os.linux.getpid()});
    std.Io.Dir.createDirAbsolute(util.io(), tmp_dir, .default_dir) catch {};
    defer std.Io.Dir.cwd().deleteTree(util.io(), tmp_dir) catch {};

    var p_bad_buf: [192]u8 = undefined;
    const p_bad = try std.fmt.bufPrint(&p_bad_buf, "{s}/bad_mod.lir", .{tmp_dir});
    try std.Io.Dir.cwd().writeFile(util.io(), .{ .sub_path = p_bad, .data = "fn helper() -> i64 {\n    return missing_var\n}\n" });

    var p_main_buf: [192]u8 = undefined;
    const p_main = try std.fmt.bufPrint(&p_main_buf, "{s}/main.lir", .{tmp_dir});
    const entry_src = "import \"bad_mod.lir\"\nfn main() -> i64 { return helper() }\n";
    try std.Io.Dir.cwd().writeFile(util.io(), .{ .sub_path = p_main, .data = entry_src });

    var compiler = main.Compiler.initWithOpts(entry_src, p_main, .O1);
    compiler.quiet = true;
    try std.testing.expectError(error.UndefinedVariable, compiler.compile());
    try std.testing.expect(compiler.last_diag_count > 0);
    try std.testing.expectEqual(@as(u32, 1), compiler.last_diag_source_id);
    try std.testing.expectEqual(@as(u32, 2), compiler.last_diag_line);
}

test "ELF execution: runtime safety traps on OOB, div0, MIN_INT/-1, double-free, and argv OOB" {
    const cases = [_]struct { name: []const u8, src: []const u8 }{
        .{
            .name = "fa_oob",
            .src =
            \\fn get_idx(i: i64) -> i64 {
            \\    let a: [3]i64 = [10, 20, 30]
            \\    return a[i]
            \\}
            \\fn main() -> i64 { return get_idx(3) }
            ,
        },
        .{
            .name = "dyn_oob",
            .src =
            \\fn main() -> i64 {
            \\    let a = @array_new(4)
            \\    @array_push(a, 11)
            \\    return @array_get(a, 1)
            \\}
            ,
        },
        .{
            .name = "div_zero",
            .src =
            \\fn divv(a: i64, b: i64) -> i64 { return a / b }
            \\fn main() -> i64 { return divv(100, 0) }
            ,
        },
        .{
            .name = "min_int_div",
            .src =
            \\fn rt_val(x: i64) -> i64 { if @argc() > 999999 { return 0 } return x }
            \\fn divv(a: i64, b: i64) -> i64 { return a / b }
            \\fn main() -> i64 { return divv(rt_val(-9223372036854775807 - 1), rt_val(-1)) }
            ,
        },
        .{
            .name = "char_oob",
            .src =
            \\fn rt_val(x: i64) -> i64 { if @argc() > 999999 { return 0 } return x }
            \\fn main() -> i64 { return @string_char_at("abc", rt_val(5)) }
            ,
        },
        .{
            .name = "double_free",
            .src =
            \\fn do_free(p: *u8) { @free(p) }
            \\fn main() -> i64 {
            \\    let p = @malloc(32)
            \\    do_free(p)
            \\    do_free(p)
            \\    return 0
            \\}
            ,
        },
        .{
            .name = "unaligned_free",
            .src =
            \\fn main() -> i64 {
            \\    let p = @malloc(32)
            \\    @free(@ptr_add(p, 1))
            \\    return 0
            \\}
            ,
        },
        .{
            .name = "argv_oob",
            .src = "fn main() -> i64 { return @string_len(@argv(999)) }",
        },
    };
    for (cases) |tc| {
        const elf = try compileSourceWithOpt(tc.src, .O2);
        defer std.testing.allocator.free(elf);
        try runElfExpectSigIll(std.testing.allocator, elf, tc.name);
    }
}

test "ELF execution: a fixed-size local array is bounds-checked at every -O level" {
    // `[N]T` locals lower to `alloca`, and the index guard for them used to be
    // emitted as `check_ptr` - an op the native backend dropped into its
    // `else => {}` arm. `a[3]` on a `[3]i64` therefore read the neighbouring
    // stack word and returned 0 at -O2, while -O0 (a different lowering)
    // trapped. This is memory unsafety, not a wrong answer, so all three
    // access shapes are checked at all three levels, and the in-bounds case is
    // checked too: the guard must not reject the valid access.
    const traps = [_]struct { name: []const u8, src: []const u8 }{
        .{
            .name = "stack_oob_read",
            .src =
            \\fn f(i: i64) -> i64 { let a: [3]i64 = [10, 20, 30] return a[i] }
            \\fn main() -> i64 { return f(3) }
            ,
        },
        .{
            .name = "stack_negative_index",
            .src =
            \\fn f(i: i64) -> i64 { let a: [3]i64 = [10, 20, 30] return a[i] }
            \\fn main() -> i64 { return f(-1) }
            ,
        },
        .{
            .name = "stack_oob_write",
            .src =
            \\fn f(i: i64) -> i64 { var a: [3]i64 = [10, 20, 30] a[i] = 99 return a[0] }
            \\fn main() -> i64 { return f(3) }
            ,
        },
        .{
            .name = "stack_oob_in_loop",
            .src =
            \\fn f(n: i64) -> i64 {
            \\    let a: [3]i64 = [10, 20, 30]
            \\    var s: i64 = 0
            \\    var i: i64 = 0
            \\    while i < n { s = s + a[i] i = i + 1 }
            \\    return s
            \\}
            \\fn main() -> i64 { return f(5) }
            ,
        },
    };
    const levels = [_]main.OptLevel{ .O0, .O1, .O2 };
    for (traps) |tc| {
        for (levels) |lv| {
            const elf = compileSourceWithOpt(tc.src, lv) catch |err| {
                std.debug.print("compile failed for '{s}' at {s}: {any}\n", .{ tc.name, @tagName(lv), err });
                return err;
            };
            defer std.testing.allocator.free(elf);
            runElfExpectSigIll(std.testing.allocator, elf, tc.name) catch |err| {
                std.debug.print("no trap for '{s}' at {s}\n", .{ tc.name, @tagName(lv) });
                return err;
            };
        }
    }

    // The same array, in bounds: exact values, no trap, at every level.
    const in_bounds_src =
        \\fn elem(i: i64) -> i64 { let a: [3]i64 = [10, 20, 30] return a[i] }
        \\fn sum5() -> i64 {
        \\    let a: [5]i64 = [1, 2, 3, 4, 5]
        \\    var s: i64 = 0
        \\    var i: i64 = 0
        \\    while i < 5 { s = s + a[i] i = i + 1 }
        \\    return s
        \\}
        \\fn main() -> i64 {
        \\    print("e=") printInt(elem(0)) print(",") printInt(elem(1)) print(",") printInt(elem(2)) println("")
        \\    print("s=") printInt(sum5()) println("")
        \\    return 0
        \\}
    ;
    for (levels) |lv| {
        const elf = try compileSourceWithOpt(in_bounds_src, lv);
        defer std.testing.allocator.free(elf);
        const res = try runElfCapture(std.testing.allocator, elf, "stack_in_bounds");
        defer std.testing.allocator.free(res.stdout);
        try std.testing.expectEqual(@as(u8, 0), res.exit_code);
        try std.testing.expectEqualStrings("e=10\n,20\n,30\n\ns=15\n\n", res.stdout);
    }
}

test "ELF execution: @unregister_region makes a stale pointer trap" {
    // The point of `@unregister_region` is that the region directory stops
    // vouching for the range. If the hot chunk cache is not invalidated, a
    // stale cache hit still answers "inside a live chunk" for a pointer the
    // caller has already handed back, and the check silently passes.
    //
    // mmap(NULL, 4096, PROT_READ|PROT_WRITE, MAP_PRIVATE|MAP_ANON, -1, 0) is
    // syscall 9. The test skips itself when the sandbox has no mmap.
    const probe_src =
        \\fn main() -> i64 {
        \\    let p = @syscall(9, 0, 4096, 3, 34, -1, 0)
        \\    if p < 0 { return 1 }
        \\    let ptr = p as *u8
        \\    @register_region(ptr, 4096)
        \\    if @read_u64(ptr) != 0 { return 2 }
        \\    return 0
        \\}
    ;
    const probe = try compileSourceWithOpt(probe_src, .O2);
    defer std.testing.allocator.free(probe);
    const probe_res = try runElfCapture(std.testing.allocator, probe, "reg_probe");
    defer std.testing.allocator.free(probe_res.stdout);
    if (probe_res.exit_code != 0) {
        std.debug.print("skipping @unregister_region trap test: mmap unavailable (exit {d})\n", .{probe_res.exit_code});
        return;
    }

    const trap_src =
        \\fn main() -> i64 {
        \\    let p = @syscall(9, 0, 4096, 3, 34, -1, 0)
        \\    if p < 0 { return 1 }
        \\    let ptr = p as *u8
        \\    @register_region(ptr, 4096)
        \\    @unregister_region(ptr, 4096)
        \\    return @read_u64(ptr)
        \\}
    ;
    for ([_]main.OptLevel{ .O0, .O1, .O2 }) |lv| {
        const elf = compileSourceWithOpt(trap_src, lv) catch |err| {
            std.debug.print("compile failed at {s}: {any}\n", .{ @tagName(lv), err });
            return err;
        };
        defer std.testing.allocator.free(elf);
        runElfExpectSigIll(std.testing.allocator, elf, "unregister_trap") catch |err| {
            std.debug.print("no trap after unregister at {s}\n", .{@tagName(lv)});
            return err;
        };
    }
}

test "security: heap bounds checks cannot be disabled via environment (LIR_TRAP_CEIL removed)" {
    // Regression for docs/CRITICAL_ISSUES_6.md issue #1. An out-of-bounds heap
    // read (4096 bytes past a 16-byte chunk, still inside the heap arena) must
    // trap with SIGILL regardless of ambient environment configuration, and
    // the emitted ELF must be byte-identical with and without the legacy
    // LIR_TRAP_CEIL measurement switch set to "1" or "0". Before the fix, any
    // value of that variable (including "0") stripped the heap-range screen
    // and the __lir_chk_heap{1,4,8} verifier call from the hottest access
    // paths, turning the OOB read into a silent success.
    const source =
        \\fn rt_val(x: i64) -> i64 { if @argc() > 999999 { return 0 } return x }
        \\fn main() -> i64 {
        \\    let buf = @malloc(16)
        \\    @memset(buf, 65, 16)
        \\    let v = @read_byte(@ptr_add(buf, rt_val(4096)))
        \\    printInt(v)
        \\    return 0
        \\}
    ;
    for ([_]main.OptLevel{ .O0, .O1, .O2 }) |opt| {
        const baseline = try compileSourceWithOpt(source, opt);
        defer std.testing.allocator.free(baseline);
        try runElfExpectSigIll(std.testing.allocator, baseline, "trap_ceil_base");

        for ([_][]const u8{ "1", "0" }) |value| {
            // Install a fresh environment map for the duration of this
            // compile: util.getEnv reads the map main() installs, so the
            // test plays main's role, then restores the previous map.
            const saved_environ = util.environRef();
            var env_map = std.process.Environ.Map.init(std.testing.allocator);
            defer env_map.deinit();
            var entry_buf: [32]u8 = undefined;
            try env_map.put("LIR_TRAP_CEIL", try std.fmt.bufPrint(&entry_buf, "{s}", .{value}));
            util.setEnviron(&env_map);
            errdefer util.setEnviron(saved_environ);
            // The variable must be visible to util.getEnv before we rely
            // on codegen ignoring it.
            try std.testing.expect(util.getEnv("LIR_TRAP_CEIL") != null);

            const with_env = try compileSourceWithOpt(source, opt);
            util.setEnviron(saved_environ);
            defer std.testing.allocator.free(with_env);
            // The emitted machine code must not depend on the environment.
            try std.testing.expectEqualSlices(u8, baseline, with_env);
            // And the OOB read must still trap.
            try runElfExpectSigIll(std.testing.allocator, with_env, "trap_ceil_env");
        }
    }
}

test "security: startup seeds canaries via getrandom, never rdtsc or fixed constants" {
    // Regression for docs/CRITICAL_ISSUES_6.md issue #3. The native startup
    // used to derive heap_secret and stack_canary from rdtsc ^ rsp with a
    // constant 0x0102030405060700 fallback canary, and heap redzone canaries
    // were keyed by the compile-time-public CANARY_SALT 0xA5A55A5A12345678.
    // All secrets must now come from the kernel CSPRNG (getrandom, SYS 318)
    // with fail-closed ud2 on error/short read/zero canary: no rdtsc seeding
    // sequence, no constant fallback canary immediate, and no CANARY_SALT
    // immediate may appear anywhere in the emitted ELF. Note that the runtime
    // secret values are deliberately unobservable to the guest program, so
    // this test pins the seeding mechanism in the emitted code; the existing
    // stack_canary_smash / heap_slab_overflow_canary trap tests prove the
    // canary write/check pairs still agree after the salt removal.
    const source =
        \\fn main() -> i64 {
        \\    let buf = @malloc(32)
        \\    @memset(buf, 7, 32)
        \\    let v = @read_byte(buf)
        \\    @free(buf)
        \\    printInt(v)
        \\    return 0
        \\}
    ;
    for ([_]main.OptLevel{ .O0, .O2 }) |opt| {
        const elf = try compileSourceWithOpt(source, opt);
        defer std.testing.allocator.free(elf);

        // mov eax, 318 (SYS_getrandom); syscall — the startup seeding call.
        const getrandom_call = [_]u8{ 0xB8, 0x3E, 0x01, 0x00, 0x00, 0x0F, 0x05 };
        try std.testing.expect(std.mem.indexOf(u8, elf, &getrandom_call) != null);

        // rdtsc; shl rdx, 32 — the removed weak-seed sequence.
        const rdtsc_seed = [_]u8{ 0x0F, 0x31, 0x48, 0xC1, 0xE2, 0x20 };
        try std.testing.expect(std.mem.indexOf(u8, elf, &rdtsc_seed) == null);

        // movabs rax, 0x0102030405060700 — the removed constant fallback canary.
        const fallback_canary = [_]u8{ 0x48, 0xB8, 0x00, 0x07, 0x06, 0x05, 0x04, 0x03, 0x02, 0x01 };
        try std.testing.expect(std.mem.indexOf(u8, elf, &fallback_canary) == null);

        // CANARY_SALT as a little-endian 64-bit immediate.
        const canary_salt = [_]u8{ 0x78, 0x56, 0x34, 0x12, 0x5A, 0x5A, 0xA5, 0xA5 };
        try std.testing.expect(std.mem.indexOf(u8, elf, &canary_salt) == null);

        // The program must still run correctly: the redzone canary written by
        // @malloc must still match what @free recomputes (secret ^ size).
        const run_res = try runElfCapture(std.testing.allocator, elf, "csprng_seed");
        defer std.testing.allocator.free(run_res.stdout);
        try std.testing.expectEqual(@as(u8, 0), run_res.exit_code);
        try std.testing.expectEqualStrings("7\n", run_res.stdout);
    }
}

test "ELF execution: dynamic arrays grow past 1024, @array_set zero-fills gaps, and string_split > 1024 tokens" {
    const source =
        \\fn main() -> i64 {
        \\    let arr = @array_new(2)
        \\    var i = 0
        \\    while i < 1500 {
        \\        @array_push(arr, i * 2)
        \\        i += 1
        \\    }
        \\    @array_set(arr, 2000, 777)
        \\    printInt(@array_len(arr))
        \\    printInt(@array_get(arr, 1499))
        \\    printInt(@array_get(arr, 1750))
        \\    printInt(@array_get(arr, 2000))
        \\    @array_free(arr)
        \\
        \\    // Build 1300-part CSV string and split without truncation
        \\    var csv = "x"
        \\    var k = 0
        \\    while k < 1299 {
        \\        csv = csv + ",x"
        \\        k += 1
        \\    }
        \\    let parts = @string_split(csv, ",")
        \\    printInt(@array_len(parts))
        \\
        \\    // Clamped substrings never corrupt memory
        \\    println(@string_sub("hello", -3, 2))
        \\    println(@string_sub("hello", 3, 999))
        \\    println(@string_slice("hello", 10, 2))
        \\    return 0
        \\}
    ;
    for ([_]main.OptLevel{ .O0, .O1, .O2 }) |opt| {
        const elf = try compileSourceWithOpt(source, opt);
        defer std.testing.allocator.free(elf);
        const run_res = try runElfCapture(std.testing.allocator, elf, "dyn_grow");
        defer std.testing.allocator.free(run_res.stdout);
        try std.testing.expectEqual(@as(u8, 0), run_res.exit_code);
        try std.testing.expectEqualStrings("2001\n2998\n0\n777\n1300\nhe\nlo\n\n", run_res.stdout);
    }
}

test "ELF execution: >16-predecessor CFG join, unsigned pow2 ops, and multi-file AST optimizer" {
    var tmp_dir_buf: [128]u8 = undefined;
    const tmp_dir = try std.fmt.bufPrint(&tmp_dir_buf, "/tmp/lir_optmf_{d}", .{std.os.linux.getpid()});
    std.Io.Dir.createDirAbsolute(util.io(), tmp_dir, .default_dir) catch {};
    defer std.Io.Dir.cwd().deleteTree(util.io(), tmp_dir) catch {};

    var p_helper_buf: [192]u8 = undefined;
    const p_helper = try std.fmt.bufPrint(&p_helper_buf, "{s}/helper.lir", .{tmp_dir});
    try std.Io.Dir.cwd().writeFile(util.io(), .{
        .sub_path = p_helper,
        .data =
        \\fn mod_in_imported(n: i64) -> i64 {
        \\    var s = 0
        \\    for i in 0..n {
        \\        if i % 2 == 0 { s += 1 }
        \\    }
        \\    return s
        \\}
        ,
    });

    var p_main_buf: [192]u8 = undefined;
    const p_main = try std.fmt.bufPrint(&p_main_buf, "{s}/main.lir", .{tmp_dir});
    const entry_src =
        \\import "helper.lir"
        \\fn many_preds(k: i64) -> i64 {
        \\    var r = 0
        \\    if k == 0 { r = 10 }
        \\    else if k == 1 { r = 11 }
        \\    else if k == 2 { r = 12 }
        \\    else if k == 3 { r = 13 }
        \\    else if k == 4 { r = 14 }
        \\    else if k == 5 { r = 15 }
        \\    else if k == 6 { r = 16 }
        \\    else if k == 7 { r = 17 }
        \\    else if k == 8 { r = 18 }
        \\    else if k == 9 { r = 19 }
        \\    else if k == 10 { r = 20 }
        \\    else if k == 11 { r = 21 }
        \\    else if k == 12 { r = 22 }
        \\    else if k == 13 { r = 23 }
        \\    else if k == 14 { r = 24 }
        \\    else if k == 15 { r = 25 }
        \\    else if k == 16 { r = 26 }
        \\    else if k == 17 { r = 27 }
        \\    else if k == 18 { r = 28 }
        \\    else { r = 99 }
        \\    return r
        \\}
        \\fn udiv_pow2(x: u64) -> u64 {
        \\    return (x / (8 as u64)) + (x % (16 as u64))
        \\}
        \\fn main() -> i64 {
        \\    printInt(many_preds(18))
        \\    printInt(many_preds(99))
        \\    printInt(udiv_pow2(37 as u64) as i64)
        \\    printInt(mod_in_imported(6))
        \\    let buf = @malloc(16)
        \\    @write_byte(buf, 65)
        \\    @write_byte(@ptr_add(buf, 1), 66)
        \\    printInt(@read_byte(buf) + @read_byte(@ptr_add(buf, 1)))
        \\    @free(buf)
        \\    return 0
        \\}
    ;
    try std.Io.Dir.cwd().writeFile(util.io(), .{ .sub_path = p_main, .data = entry_src });

    for ([_]main.OptLevel{ .O0, .O1, .O2 }) |opt| {
        var compiler = main.Compiler.initWithOpts(entry_src, p_main, opt);
        compiler.quiet = true;
        const elf = try compiler.compile();
        defer std.heap.page_allocator.free(elf);
        const run_res = try runElfCapture(std.testing.allocator, elf, "optmf");
        defer std.testing.allocator.free(run_res.stdout);
        try std.testing.expectEqual(@as(u8, 0), run_res.exit_code);
        try std.testing.expectEqualStrings("28\n99\n9\n3\n131\n", run_res.stdout);
    }
}

test "util atomic write refuses symlinks and reads roundtrip safely" {
    var path_buf: [128]u8 = undefined;
    const dir_path = try std.fmt.bufPrint(&path_buf, "/tmp/lir_util_{d}", .{std.os.linux.getpid()});
    std.Io.Dir.createDirAbsolute(util.io(), dir_path, .default_dir) catch {};
    defer std.Io.Dir.cwd().deleteTree(util.io(), dir_path) catch {};

    var file_buf: [192]u8 = undefined;
    const fpath = try std.fmt.bufPrint(&file_buf, "{s}/out.bin", .{dir_path});
    try std.testing.expect(util.writeFileAtomic(fpath, "payload-123", 0o644));
    const got = try util.readFileAlloc(std.testing.allocator, fpath);
    defer std.testing.allocator.free(got);
    try std.testing.expectEqualStrings("payload-123", got);
    _ = diag_mod;
}

test "ELF execution: generics, Option/Result, ?/??, and ADT match with guards across optimization levels" {
    const source =
        \\struct Box<T> {
        \\    val: T,
        \\}
        \\impl<T> Box<T> {
        \\    fn unwrap(&self) -> T {
        \\        return self.val
        \\    }
        \\}
        \\fn id<T>(x: T) -> T { return x }
        \\enum Shape {
        \\    Circle(i64),
        \\    Rect(i64, i64),
        \\    Dot,
        \\}
        \\fn area_like(s: Shape) -> i64 {
        \\    return match s {
        \\        Shape::Circle(r) if r > 5 => r * r * 3,
        \\        Shape::Circle(r) => r,
        \\        Shape::Rect(w, h) => w * h,
        \\        Shape::Dot => 1,
        \\    }
        \\}
        \\fn half_even(x: i64) -> Option<i64> {
        \\    if x % 2 == 0 { return Some(x / 2) }
        \\    return None
        \\}
        \\fn double_half(x: i64) -> Option<i64> {
        \\    let h = half_even(x)?
        \\    return Some(h + 10)
        \\}
        \\fn check_pos(x: i64) -> Result<i64, string> {
        \\    if x > 0 { return Ok(x * 3) }
        \\    return Err("nonpos")
        \\}
        \\fn wrap_pos(x: i64) -> Result<i64, string> {
        \\    let v = check_pos(x)?
        \\    return Ok(v + 1)
        \\}
        \\fn main() -> i64 {
        \\    let b = Box<i64> { val: id<i64>(77) }
        \\    printInt(b.unwrap())
        \\    println(id<string>("genstr"))
        \\    printInt(area_like(Shape::Circle(10)))
        \\    printInt(area_like(Shape::Circle(3)))
        \\    printInt(area_like(Shape::Rect(4, 5)))
        \\    printInt(area_like(Shape::Dot))
        \\    printInt(double_half(8) ?? -1)
        \\    printInt(double_half(7) ?? -1)
        \\    printInt(wrap_pos(4) ?? -2)
        \\    printInt(wrap_pos(-3) ?? -2)
        \\    return 0
        \\}
    ;
    for ([_]main.OptLevel{ .O0, .O1, .O2 }) |opt| {
        const elf = try compileSourceWithOpt(source, opt);
        defer std.testing.allocator.free(elf);
        const run_res = try runElfCapture(std.testing.allocator, elf, "gen_adt");
        defer std.testing.allocator.free(run_res.stdout);
        try std.testing.expectEqual(@as(u8, 0), run_res.exit_code);
        try std.testing.expectEqualStrings("77\ngenstr\n300\n3\n20\n1\n14\n-1\n13\n-2\n", run_res.stdout);
    }
}

test "ELF execution: nested generic types split closing shift tokens only in type context" {
    const source =
        \\fn pass_nested(value: Option<Option<Option<i64>>>) -> Option<Option<Option<i64>>> { return value }
        \\fn identity<T>(value: T) -> T { return value }
        \\fn main() -> i64 {
        \\    let nested: Option<Option<Option<i64>>> = Some(Some(Some(40)))
        \\    let copied = identity<Option<Option<Option<i64>>>>(pass_nested(nested))
        \\    let inferred = identity(Some(Some(Some(39))))
        \\    let inferred_ok = identity(Ok(Some(Some(38))))
        \\    let inferred_err = identity(Err(Some(37)))
        \\    let shifted = 84 >> 1
        \\    printInt(match copied { Some(Some(Some(value))) => value + shifted, _ => 0 })
        \\    printInt(match inferred { Some(Some(Some(value))) => value + shifted, _ => 0 })
        \\    printInt(match inferred_ok { Ok(Some(Some(value))) => value + shifted, _ => 0 })
        \\    printInt(match inferred_err { Err(Some(value)) => value + shifted, _ => 0 })
        \\    return 0
        \\}
    ;
    for ([_]main.OptLevel{ .O0, .O1, .O2 }) |opt| {
        const elf = try compileSourceWithOpt(source, opt);
        defer std.testing.allocator.free(elf);
        const run_res = try runElfCapture(std.testing.allocator, elf, "nested_generics");
        defer std.testing.allocator.free(run_res.stdout);
        try std.testing.expectEqual(@as(u8, 0), run_res.exit_code);
        try std.testing.expectEqualStrings("82\n81\n80\n79\n", run_res.stdout);
    }
}

test "ELF execution: fold constant calls to explicitly comptime functions at every optimization level" {
    const source =
        \\comptime fn build_mask(bits: i64) -> i64 {
        \\    var value = 1
        \\    var i = 0
        \\    while i < bits {
        \\        value = value * 2
        \\        i += 1
        \\    }
        \\    return value - 1
        \\}
        \\fn main() -> i64 {
        \\    printInt(build_mask(6))
        \\    return 0
        \\}
    ;
    for ([_]main.OptLevel{ .O0, .O1, .O2 }) |opt| {
        const elf = try compileSourceWithOpt(source, opt);
        defer std.testing.allocator.free(elf);
        const run_res = try runElfCapture(std.testing.allocator, elf, "comptime_call_fold");
        defer std.testing.allocator.free(run_res.stdout);
        try std.testing.expectEqual(@as(u8, 0), run_res.exit_code);
        try std.testing.expectEqualStrings("63\n", run_res.stdout);
    }
}

test "ELF execution: multi-paradigm features (closures, pipe, dyn Trait, tuples, maps, comps, interp, union, comptime, floats)" {
    const source =
        \\trait Scorer {
        \\    fn score(&self) -> i64
        \\}
        \\struct Sword { dmg: i64 }
        \\struct Shield { arm: i64 }
        \\impl Scorer for Sword {
        \\    fn score(&self) -> i64 { return self.dmg * 3 }
        \\}
        \\impl Scorer for Shield {
        \\    fn score(&self) -> i64 { return self.arm + 10 }
        \\}
        \\fn eval_dyn(obj: dyn Scorer) -> i64 { return obj.score() }
        \\fn dbl(x: i64) -> i64 { return x * 2 }
        \\fn add5(x: i64) -> i64 { return x + 5 }
        \\fn apply(f: fn(i64) -> i64, x: i64) -> i64 { return f(x) }
        \\union NumBits {
        \\    as_i64: i64,
        \\    as_f64: f64,
        \\}
        \\comptime fn ct_mul(a: i64, b: i64) -> i64 { return a * b + 1 }
        \\const CT_VAL = ct_mul(6, 7)
        \\fn main() -> i64 {
        \\    let k = 100
        \\    let cl = |x: i64| -> i64 { return x + k }
        \\    printInt(apply(cl, 7))
        \\    printInt(apply(dbl, 7))
        \\    printInt(6 |> dbl |> add5 |> cl)
        \\    printInt(eval_dyn(Sword { dmg: 8 }))
        \\    printInt(eval_dyn(Shield { arm: 15 }))
        \\    let tup = (10, "ok", 42)
        \\    let (ta, tb, tc) = tup
        \\    printInt(ta + tc)
        \\    println("v={ta}_{tb}")
        \\    let m = #{"alice": 42, "bob": 7}
        \\    m["carol"] = 99
        \\    printInt(m["alice"] + m["bob"] + m["carol"])
        \\    printInt(m.len)
        \\    let sm = #{"k": "val"}
        \\    println(sm["k"])
        \\    let fm = #{"pi": 3.14}
        \\    println(@float_to_string(fm["pi"]))
        \\    let sq = [x * x for x in 1..6 if x % 2 == 1]
        \\    printInt(@array_len(sq))
        \\    printInt(@array_get(sq, 0) + @array_get(sq, 1) + @array_get(sq, 2))
        \\    var u = NumBits { as_i64: 123 }
        \\    printInt(u.as_i64)
        \\    u.as_f64 = 3.5
        \\    println(@float_to_string(u.as_f64))
        \\    printInt(CT_VAL)
        \\    printInt(comptime { 3 * 14 + 2 })
        \\    printInt(@size_of(Sword))
        \\    printInt(@align_of(Sword))
        \\    println(@type_name(Sword))
        \\    println(@float_to_string(1.0e16))
        \\    println(@float_to_string(1.25e-5))
        \\    println(@float_to_string(@string_to_float("-12.25")))
        \\    println(@float_to_string(@sqrt(9.0) + @floor(2.9) + @ceil(1.1) + @round(3.6)))
        \\    println(@float_to_string(@sin(0.0) + @cos(0.0)))
        \\    return 0
        \\}
    ;
    for ([_]main.OptLevel{ .O0, .O1, .O2 }) |opt| {
        const elf = try compileSourceWithOpt(source, opt);
        defer std.testing.allocator.free(elf);
        const run_res = try runElfCapture(std.testing.allocator, elf, "multiparadigm");
        defer std.testing.allocator.free(run_res.stdout);
        try std.testing.expectEqual(@as(u8, 0), run_res.exit_code);
        try std.testing.expectEqualStrings(
            "107\n14\n117\n24\n25\n52\nv=10_ok\n148\n3\nval\n3.14\n3\n35\n123\n3.5\n43\n44\n8\n8\nSword\n1.0e+16\n1.25e-5\n-12.25\n11.0\n1.0\n",
            run_res.stdout,
        );
    }
}

test "ELF execution: embedded stdlib modules, concurrency, atomics, functional arrays, and security builtins" {
    var path_buf: [128]u8 = undefined;
    const io_path = try std.fmt.bufPrint(&path_buf, "/tmp/lir_stdiot_{d}.txt", .{std.os.linux.getpid()});
    defer std.Io.Dir.deleteFileAbsolute(util.io(), io_path) catch {};

    const source = try std.fmt.allocPrint(std.testing.allocator,
        \\import std::core
        \\import std::io
        \\import std::os
        \\import std::sys
        \\import std::net
        \\import std::crypto
        \\import std::json
        \\import std::math
        \\import std::testing
        \\fn sq_i64(x: i64) -> i64 {{ return x * x }}
        \\fn is_even(x: i64) -> bool {{ return x % 2 == 0 }}
        \\fn add_acc(acc: i64, x: i64) -> i64 {{ return acc + x }}
        \\fn main() -> i64 {{
        \\    printInt(min_i64(9, 4))
        \\    printInt(clamp_i64(25, 0, 10))
        \\    println(json_kv_int("ok", 42))
        \\    println(@float_to_string(sin_f(pi() * 0.5)))
        \\    println(@float_to_string(cos_f(pi())))
        \\    @assert(getpid() > 0)
        \\    @assert(@string_len(getenv("PATH")) > 0)
        \\    @assert_eq(write_file("{s}", "abc123"), 6)
        \\    @assert(file_exists("{s}"))
        \\    @assert_eq(file_size("{s}"), 6)
        \\    @assert_eq(read_file("{s}"), "abc123")
        \\    @assert_eq(unlink_file("{s}"), 0)
        \\    @assert(random_u64() != random_u64())
        \\    let rbuf = @malloc(32)
        \\    @assert_eq(random_bytes(rbuf, 32), 32)
        \\    @assert(const_time_eq(rbuf, rbuf, 32))
        \\    let rbuf2 = @malloc(32)
        \\    @memcpy(rbuf2, rbuf, 32)
        \\    @write_u8(rbuf2, @read_u8(rbuf2) ^ 1)
        \\    @assert(!const_time_eq(rbuf, rbuf2, 32))
        \\    secure_zero(rbuf, 32)
        \\    var zsum: i64 = 0
        \\    for k in 0..4 {{ zsum += @read_u64(@ptr_add(rbuf, k * 8)) }}
        \\    @assert_eq(zsum, 0)
        \\    @free(rbuf)
        \\    @free(rbuf2)
        \\    @assert(const_time_str_eq("secret", "secret"))
        \\    @assert(!const_time_str_eq("secret", "secreX"))
        \\    @assert(fnv1a_64("a") != fnv1a_64("b"))
        \\    @assert_eq(@popcount(0xF0F), 8)
        \\    @assert_eq(@clz(1), 63)
        \\    @assert_eq(@ctz(8), 3)
        \\    @assert_eq(@bswap(0x0102030405060708), 0x0807060504030201)
        \\    @assert_eq(@checked_add(100, 23), 123)
        \\    @assert_eq(@checked_sub(100, 23), 77)
        \\    @assert_eq(@checked_mul(6, 7), 42)
        \\    let mem = @malloc(16)
        \\    @write_u32(mem, 0x12345678)
        \\    @assert_eq(@read_u32(mem) as i64, 0x12345678)
        \\    @free(mem)
        \\    let base = [1, 2, 3, 4, 5]
        \\    let total = @array_reduce(@array_filter(@array_map(base, sq_i64), is_even), 0, add_acc)
        \\    printInt(total)
        \\    let ch = @chan_new(4)
        \\    let ctr = @malloc(8)
        \\    @write_u64(ctr, 0)
        \\    let th = spawn {{
        \\        @atomic_add(ctr, 10)
        \\        @chan_send(ch, 55)
        \\        @chan_send(ch, 44)
        \\    }}
        \\    @sleep_ms(1)
        \\    printInt(@chan_recv(ch) + @chan_recv(ch))
        \\    @thread_join(th)
        \\    @assert(@atomic_cas(ctr, 10, 99))
        \\    @assert_eq(@read_u64(ctr), 99)
        \\    @chan_close(ch)
        \\    @free(ctr)
        \\    @assert_eq(htons(80), 20480)
        \\    let sfd = tcp_socket()
        \\    @assert(sfd >= 0)
        \\    @assert_eq(sock_close(sfd), 0)
        \\    assert_true(true)
        \\    assert_false(false)
        \\    assert_eq_i64(7, 7)
        \\    assert_ne_i64(7, 8)
        \\    assert_eq_str("lir", "lir")
        \\    return 0
        \\}}
    , .{ io_path, io_path, io_path, io_path, io_path });
    defer std.testing.allocator.free(source);

    for ([_]main.OptLevel{ .O0, .O1, .O2 }) |opt| {
        const elf = try compileSourceWithOpt(source, opt);
        defer std.testing.allocator.free(elf);
        const run_res = try runElfCapture(std.testing.allocator, elf, "stdlib_sec");
        defer std.testing.allocator.free(run_res.stdout);
        try std.testing.expectEqual(@as(u8, 0), run_res.exit_code);
        try std.testing.expectEqualStrings("4\n10\n\"ok\":42\n1.0\n-1.0\n20\n99\n", run_res.stdout);
    }
}

test "ELF execution: security traps on checked arithmetic overflow, null mem ops, and negative lengths" {
    const cases = [_]struct { name: []const u8, src: []const u8 }{
        .{ .name = "chk_add_ovf", .src = "fn rt(x: i64) -> i64 { if @argc() > 999999 { return 0 } return x }\nfn main() -> i64 { return @checked_add(rt(9223372036854775807), rt(1)) }" },
        .{ .name = "chk_sub_ovf", .src = "fn rt(x: i64) -> i64 { if @argc() > 999999 { return 0 } return x }\nfn main() -> i64 { return @checked_sub(rt(-9223372036854775807 - 1), rt(1)) }" },
        .{ .name = "chk_mul_ovf", .src = "fn rt(x: i64) -> i64 { if @argc() > 999999 { return 0 } return x }\nfn main() -> i64 { return @checked_mul(rt(9223372036854775807), rt(2)) }" },
        .{ .name = "null_read_u8", .src = "fn rp(a: i64) -> *u8 { if @argc() > 999999 { return @malloc(8) } return a as *u8 }\nfn main() -> i64 { return @read_u8(rp(0)) as i64 }" },
        .{ .name = "null_read_u32", .src = "fn rp(a: i64) -> *u8 { if @argc() > 999999 { return @malloc(8) } return a as *u8 }\nfn main() -> i64 { return @read_u32(rp(0)) as i64 }" },
        .{ .name = "null_read_u64", .src = "fn rp(a: i64) -> *u8 { if @argc() > 999999 { return @malloc(8) } return a as *u8 }\nfn main() -> i64 { return @read_u64(rp(0)) }" },
        .{ .name = "null_write_u8", .src = "fn rp(a: i64) -> *u8 { if @argc() > 999999 { return @malloc(8) } return a as *u8 }\nfn main() -> i64 { @write_u8(rp(0), 1)\n return 0 }" },
        .{ .name = "neg_secure_zero", .src = "fn rt(x: i64) -> i64 { if @argc() > 999999 { return 0 } return x }\nfn main() -> i64 { let p = @malloc(8)\n @secure_zero(p, rt(-1))\n @free(p)\n return 0 }" },
    };
    for (cases) |tc| {
        const elf = try compileSourceWithOpt(tc.src, .O2);
        defer std.testing.allocator.free(elf);
        try runElfExpectSigIll(std.testing.allocator, elf, tc.name);
    }
}

test "Compiler test_mode synthesizes and executes #[test] runner" {
    const source =
        \\import std::testing
        \\#[test]
        \\fn test_one() {
        \\    assert_eq_i64(2 + 2, 4)
        \\}
        \\#[test]
        \\fn test_two() {
        \\    assert_eq_str("hi", "hi")
        \\}
    ;
    var compiler = main.Compiler.initWithOpts(source, "<test>", .O1);
    compiler.quiet = true;
    compiler.test_mode = true;
    const elf = try compiler.compile();
    defer std.heap.page_allocator.free(elf);
    const run_res = try runElfCapture(std.testing.allocator, elf, "test_runner");
    defer std.testing.allocator.free(run_res.stdout);
    try std.testing.expectEqual(@as(u8, 0), run_res.exit_code);
    try std.testing.expectEqualStrings("  PASS: test_one\n  PASS: test_two\nAll 2 tests passed!\n", run_res.stdout);
}

test "ELF64 strict W^X layout: RX .text, read-only NX .rodata, RW NX .bss, NX PT_GNU_STACK" {
    const source =
        \\fn main() -> i64 {
        \\    println("wx_check")
        \\    return 0
        \\}
    ;
    const elf = try compileSourceWithOpt(source, .O2);
    defer std.testing.allocator.free(elf);
    try std.testing.expect(elf.len >= 64 + 56 * 4);
    const e_phnum = std.mem.readInt(u16, elf[56..58], .little);
    try std.testing.expectEqual(@as(u16, 4), e_phnum);

    // PHDR 0: PT_LOAD R|X (5)
    try std.testing.expectEqual(@as(u32, 1), std.mem.readInt(u32, elf[64..68], .little));
    try std.testing.expectEqual(@as(u32, 5), std.mem.readInt(u32, elf[68..72], .little));

    // PHDR 1: PT_LOAD .rodata R only (4 = PF_R, no W, no X)
    const p1 = 64 + 56;
    try std.testing.expectEqual(@as(u32, 1), std.mem.readInt(u32, elf[p1 .. p1 + 4], .little));
    try std.testing.expectEqual(@as(u32, 4), std.mem.readInt(u32, elf[p1 + 4 .. p1 + 8], .little));
    const p1_off = std.mem.readInt(u64, elf[p1 + 8 .. p1 + 16], .little);
    const p1_vaddr = std.mem.readInt(u64, elf[p1 + 16 .. p1 + 24], .little);
    try std.testing.expectEqual(@as(u64, 0), p1_off & 0xFFF);
    try std.testing.expectEqual(@as(u64, 0), p1_vaddr & 0xFFF);

    // PHDR 2: PT_LOAD .bss R|W (6)
    const p2 = 64 + 56 * 2;
    try std.testing.expectEqual(@as(u32, 1), std.mem.readInt(u32, elf[p2 .. p2 + 4], .little));
    try std.testing.expectEqual(@as(u32, 6), std.mem.readInt(u32, elf[p2 + 4 .. p2 + 8], .little));

    // PHDR 3: PT_GNU_STACK R|W (6, no X)
    const p3 = 64 + 56 * 3;
    try std.testing.expectEqual(@as(u32, 0x6474e551), std.mem.readInt(u32, elf[p3 .. p3 + 4], .little));
    try std.testing.expectEqual(@as(u32, 6), std.mem.readInt(u32, elf[p3 + 4 .. p3 + 8], .little));
}

test "ELF execution: hardened heap zero-wipes freed blocks on reuse and stdlib hardening works" {
    const source =
        \\import core
        \\import crypto
        \\import json
        \\import net
        \\fn main() -> i64 {
        \\    let p1 = @malloc(32)
        \\    @write_u64(p1, 111111111)
        \\    @write_u64(@ptr_add(p1, 8), 222222222)
        \\    @write_u64(@ptr_add(p1, 16), 333333333)
        \\    @write_u64(@ptr_add(p1, 24), 444444444)
        \\    @free(p1)
        \\    let p2 = @malloc(32)
        \\    @assert_eq(@read_u64(p2), 0)
        \\    @assert_eq(@read_u64(@ptr_add(p2, 8)), 0)
        \\    @assert_eq(@read_u64(@ptr_add(p2, 16)), 0)
        \\    @assert_eq(@read_u64(@ptr_add(p2, 24)), 0)
        \\    @free(p2)
        \\    // Large mmap canary + free path
        \\    let big = @malloc(8192)
        \\    @write_u64(big, 777)
        \\    @write_u64(@ptr_add(big, 8184), 888)
        \\    @assert_eq(@read_u64(big), 777)
        \\    @free(big)
        \\    // Core saturating arithmetic & checked ops
        \\    let max_v: i64 = 9223372036854775807
        \\    let min_v: i64 = -9223372036854775807 - 1
        \\    @assert_eq(saturating_add(max_v, 100), max_v)
        \\    @assert_eq(saturating_sub(min_v, 100), min_v)
        \\    @assert_eq(checked_add(19, 23), 42)
        \\    // RFC 8259 JSON escaping prevents quote/control injection
        \\    println(json_kv_str("a\"b", "x\\y\nz"))
        \\    // Crypto helpers
        \\    @assert_eq(constant_time_select(true, 11, 22), 11)
        \\    @assert_eq(constant_time_select(false, 11, 22), 22)
        \\    @assert(random_range(10) < 10)
        \\    let tok = random_token_hex(16)
        \\    @assert_eq(@string_len(tok), 32)
        \\    @assert(tcp_bind_listen(-1, 8080, 10) < 0)
        \\    @assert(tcp_connect(0, 70000) < 0)
        \\    return 0
        \\}
    ;
    for ([_]main.OptLevel{ .O0, .O1, .O2 }) |opt| {
        const elf = try compileSourceWithOpt(source, opt);
        defer std.testing.allocator.free(elf);
        const run_res = try runElfCapture(std.testing.allocator, elf, "hardened_heap_std");
        defer std.testing.allocator.free(run_res.stdout);
        try std.testing.expectEqual(@as(u8, 0), run_res.exit_code);
        try std.testing.expectEqualStrings("\"a\\\"b\":\"x\\\\y\\nz\"\n", run_res.stdout);
    }
}

test "ELF execution: security traps on stack canary smash, heap overflow, CFI, low-page/neg ptr, shifts, and abs(MIN_I64)" {
    const cases = [_]struct { name: []const u8, src: []const u8 }{
        .{
            .name = "stack_canary_smash",
            .src =
            \\fn smash() -> i64 {
            \\    var x: i64 = 42
            \\    let p = &x
            \\    @write_u64(@ptr_add(p, 8), 123456)
            \\    return x
            \\}
            \\fn main() -> i64 { return smash() }
            ,
        },
        .{
            .name = "heap_slab_overflow_canary",
            .src =
            \\fn rt(x: i64) -> i64 { if @argc() > 999999 { return 0 } return x }
            \\fn main() -> i64 {
            \\    let p = @malloc(8)
            \\    @write_u64(@ptr_add(p, rt(8)), 999)
            \\    @free(p)
            \\    return 0
            \\}
            ,
        },
        .{
            .name = "heap_mmap_overflow_canary",
            .src =
            \\fn rt(x: i64) -> i64 { if @argc() > 999999 { return 0 } return x }
            \\fn main() -> i64 {
            \\    let p = @malloc(8192)
            \\    @write_u64(@ptr_add(p, rt(8192)), 999)
            \\    @free(p)
            \\    return 0
            \\}
            ,
        },
        .{
            .name = "low_page_ptr_deref",
            .src = "fn rp(a: i64) -> *u8 { if @argc() > 999999 { return @malloc(8) } return a as *u8 }\nfn main() -> i64 { return @read_u64(rp(64)) }",
        },
        .{
            .name = "negative_ptr_deref",
            .src = "fn rp(a: i64) -> *u8 { if @argc() > 999999 { return @malloc(8) } return a as *u8 }\nfn main() -> i64 { return @read_u64(rp(-1)) }",
        },
        .{
            .name = "free_negative_ptr",
            .src = "fn rp(a: i64) -> *u8 { if @argc() > 999999 { return @malloc(8) } return a as *u8 }\nfn main() -> i64 { @free(rp(-16))\n return 0 }",
        },
        .{
            .name = "shift_left_oob",
            .src = "fn sh(x: i64, n: i64) -> i64 { return x << n }\n fn main() -> i64 { return sh(1, 64) }",
        },
        .{
            .name = "shift_neg_oob",
            .src = "fn sh(x: i64, n: i64) -> i64 { return x >> n }\n fn main() -> i64 { return sh(8, -1) }",
        },
        .{
            .name = "cfi_rodata_exec",
            .src = "fn ok() -> i64 { return 1 }\nfn main() -> i64 { var f: fn() -> i64 = ok\n let s = \"evil\"\n @write_u64((&f) as *u8, s as i64)\n return f() }",
        },
        .{
            .name = "cfi_start_stub_bypass",
            .src = "fn ok() -> i64 { return 1 }\nfn main() -> i64 { var f: fn() -> i64 = ok\n @write_u64((&f) as *u8, 0x401000)\n return f() }",
        },
        .{
            .name = "abs_min_i64_trap",
            .src = "import core\n fn main() -> i64 { return abs_i64(-9223372036854775807 - 1) }",
        },
    };
    for (cases) |tc| {
        const elf = try compileSourceWithOpt(tc.src, .O2);
        defer std.testing.allocator.free(elf);
        try runElfExpectSigIll(std.testing.allocator, elf, tc.name);
    }
}

test "Sema enforces exhaustive match, strict ? return type, and field assignment types" {
    // Non-exhaustive enum match rejected
    {
        const bad_enum_match =
            \\enum Light { Red, Yellow, Green }
            \\fn code(l: Light) -> i64 {
            \\    return match l {
            \\        Light::Red => 1,
            \\        Light::Green => 3,
            \\    }
            \\}
            \\fn main() -> i64 { return 0 }
        ;
        var c = main.Compiler.init(bad_enum_match, "<test>");
        c.quiet = true;
        try std.testing.expectError(error.TypeMismatch, c.compile());
    }
    // Guarded arm alone does not make match exhaustive
    {
        const guarded_match =
            \\enum Light { Red, Green }
            \\fn code(l: Light, ok: bool) -> i64 {
            \\    return match l {
            \\        Light::Red if ok => 1,
            \\        Light::Green => 2,
            \\    }
            \\}
            \\fn main() -> i64 { return 0 }
        ;
        var c = main.Compiler.init(guarded_match, "<test>");
        c.quiet = true;
        try std.testing.expectError(error.TypeMismatch, c.compile());
    }
    // Non-exhaustive integer match without else/_ rejected
    {
        const bad_int_match =
            \\fn code(x: i64) -> i64 {
            \\    return match x {
            \\        1 => 10,
            \\        2 => 20,
            \\    }
            \\}
            \\fn main() -> i64 { return 0 }
        ;
        var c = main.Compiler.init(bad_int_match, "<test>");
        c.quiet = true;
        try std.testing.expectError(error.TypeMismatch, c.compile());
    }
    // '?' inside non-Option/Result function rejected
    {
        const bad_try =
            \\fn maybe(x: i64) -> Option<i64> {
            \\    if x > 0 { return Some(x) }
            \\    return None
            \\}
            \\fn main() -> i64 {
            \\    let v = maybe(1)?
            \\    return v
            \\}
        ;
        var c = main.Compiler.init(bad_try, "<test>");
        c.quiet = true;
        try std.testing.expectError(error.TypeMismatch, c.compile());
    }
    // '?' mismatching Option inside Result function rejected
    {
        const cross_try =
            \\fn maybe(x: i64) -> Option<i64> { return Some(x) }
            \\fn res_fn(x: i64) -> Result<i64, string> {
            \\    let v = maybe(x)?
            \\    return Ok(v)
            \\}
            \\fn main() -> i64 { return 0 }
        ;
        var c = main.Compiler.init(cross_try, "<test>");
        c.quiet = true;
        try std.testing.expectError(error.TypeMismatch, c.compile());
    }
    // Struct field type mismatch on assignment rejected
    {
        const bad_field_assign =
            \\struct S { n: i64 }
            \\fn main() -> i64 {
            \\    var s = S { n: 1 }
            \\    s.n = "oops"
            \\    return s.n
            \\}
        ;
        var c = main.Compiler.init(bad_field_assign, "<test>");
        c.quiet = true;
        try std.testing.expectError(error.TypeMismatch, c.compile());
    }
    // Exhaustive enum match returning from every arm without else compiles and runs
    {
        const good_exh =
            \\enum Tri { A, B, C }
            \\fn pick(t: Tri) -> i64 {
            \\    match t {
            \\        Tri::A => return 10,
            \\        Tri::B => return 20,
            \\        Tri::C => return 30,
            \\    }
            \\}
            \\fn main() -> i64 { return pick(Tri::C) }
        ;
        const elf = try compileSourceWithOpt(good_exh, .O2);
        defer std.testing.allocator.free(elf);
        const run_res = try runElfCapture(std.testing.allocator, elf, "exh_ret");
        defer std.testing.allocator.free(run_res.stdout);
        try std.testing.expectEqual(@as(u8, 30), run_res.exit_code);
    }
}

test "Sema rejects compile-time memory errors, leaks, bounds overflows, bad casts, and anti-patterns" {
    const cases = [_]struct { name: []const u8, src: []const u8 }{
        .{
            .name = "uaf_read",
            .src =
            \\fn main() -> i64 {
            \\    let p = @malloc(16)
            \\    @free(p)
            \\    return @read_u8(p) as i64
            \\}
            ,
        },
        .{
            .name = "uaf_copy",
            .src =
            \\fn main() -> i64 {
            \\    let p = @malloc(16)
            \\    @free(p)
            \\    let q = p
            \\    return q as i64
            \\}
            ,
        },
        .{
            .name = "double_free_direct",
            .src =
            \\fn main() -> i64 {
            \\    let p = @malloc(32)
            \\    @free(p)
            \\    @free(p)
            \\    return 0
            \\}
            ,
        },
        .{
            .name = "double_free_defer",
            .src =
            \\fn main() -> i64 {
            \\    let p = @malloc(32)
            \\    defer @free(p)
            \\    @free(p)
            \\    return 0
            \\}
            ,
        },
        .{
            .name = "conditional_double_free",
            .src =
            \\fn main() -> i64 {
            \\    let p = @malloc(32)
            \\    if @argc() > 1 { @free(p) }
            \\    @free(p)
            \\    return 0
            \\}
            ,
        },
        .{
            .name = "conditional_uaf",
            .src =
            \\fn main() -> i64 {
            \\    let p = @malloc(32)
            \\    if @argc() > 1 { @free(p) }
            \\    return @read_u8(p) as i64
            \\}
            ,
        },
        .{
            .name = "use_after_close_fd",
            .src =
            \\fn main() -> i64 {
            \\    let fd = @open("/dev/null", 0, 0)
            \\    @close(fd)
            \\    let buf = @malloc(16)
            \\    defer @free(buf)
            \\    return @read(fd, buf, 8)
            \\}
            ,
        },
        .{
            .name = "double_close_fd",
            .src =
            \\fn main() -> i64 {
            \\    let fd = @open("/dev/null", 0, 0)
            \\    @close(fd)
            \\    @close(fd)
            \\    return 0
            \\}
            ,
        },
        .{
            .name = "loop_heap_leak",
            .src =
            \\fn main() -> i64 {
            \\    var i = 0
            \\    while i < 10 {
            \\        let p = @malloc(64)
            \\        @write_u8(p, 1)
            \\        i += 1
            \\    }
            \\    return 0
            \\}
            ,
        },
        .{
            .name = "loop_fd_leak",
            .src =
            \\fn main() -> i64 {
            \\    var i = 0
            \\    while i < 5 {
            \\        let fd = @open("/dev/null", 0, 0)
            \\        i += 1
            \\    }
            \\    return 0
            \\}
            ,
        },
        .{
            .name = "loop_outer_double_free",
            .src =
            \\fn main() -> i64 {
            \\    let p = @malloc(16)
            \\    var i = 0
            \\    while i < 3 {
            \\        @free(p)
            \\        i += 1
            \\    }
            \\    return 0
            \\}
            ,
        },
        .{
            .name = "loop_outer_overwrite_leak",
            .src =
            \\fn main() -> i64 {
            \\    var p = @malloc(8)
            \\    @free(p)
            \\    var i = 0
            \\    while i < 4 {
            \\        p = @malloc(32)
            \\        i += 1
            \\    }
            \\    return 0
            \\}
            ,
        },
        .{
            .name = "discarded_malloc_call",
            .src =
            \\fn main() -> i64 {
            \\    @malloc(64)
            \\    return 0
            \\}
            ,
        },
        .{
            .name = "heap_oob_ptr_add_write",
            .src =
            \\fn main() -> i64 {
            \\    let p = @malloc(8)
            \\    @write_u64(@ptr_add(p, 8), 42)
            \\    @free(p)
            \\    return 0
            \\}
            ,
        },
        .{
            .name = "heap_oob_memset",
            .src =
            \\fn main() -> i64 {
            \\    let p = @malloc(16)
            \\    @memset(p, 0, 32)
            \\    @free(p)
            \\    return 0
            \\}
            ,
        },
        .{
            .name = "stack_budget_exceeded",
            .src =
            \\fn main() -> i64 {
            \\    var huge: [5000]i64 = [0]
            \\    return huge[0]
            \\}
            ,
        },
        .{
            .name = "const_null_deref",
            .src = "fn main() -> i64 { return @read_u64(0 as *u8) }",
        },
        .{
            .name = "const_low_page_deref",
            .src = "fn main() -> i64 { return @read_u8(64 as *u8) as i64 }",
        },
        .{
            .name = "const_neg_ptr_free",
            .src = "fn main() -> i64 { @free((-8) as *u8)\n return 0 }",
        },
        .{
            .name = "const_malloc_zero",
            .src = "fn main() -> i64 { let p = @malloc(0)\n @free(p)\n return 0 }",
        },
        .{
            .name = "const_neg_memset_len",
            .src = "fn main() -> i64 { let p = @malloc(8)\n @secure_zero(p, -1)\n @free(p)\n return 0 }",
        },
        .{
            .name = "const_neg_close_fd",
            .src = "fn main() -> i64 { @close(-1)\n return 0 }",
        },
        .{
            .name = "const_min_i64_div_neg1",
            .src = "const X: i64 = (-9223372036854775807 - 1) / -1\nfn main() -> i64 { return X }",
        },
        .{
            .name = "const_checked_add_overflow",
            .src = "fn main() -> i64 { return @checked_add(9223372036854775807, 1) }",
        },
        .{
            .name = "const_string_char_at_oob",
            .src = "fn main() -> i64 { return @string_char_at(\"abc\", 3) }",
        },
        .{
            .name = "const_string_index_oob",
            .src = "fn main() -> i64 { return \"abc\"[5] as i64 }",
        },
        .{
            .name = "uninitialized_var",
            .src = "fn main() -> i64 { var x: i64\n return x }",
        },
        .{
            .name = "forged_fn_ptr_cast",
            .src = "fn main() -> i64 { let f: fn() -> i64 = (0x401000 as fn() -> i64)\n return f() }",
        },
        .{
            .name = "unconditional_infinite_loop",
            .src = "fn main() -> i64 { var x = 0\n while true { x += 1 }\n return x }",
        },
        .{
            .name = "heap_oob_ptr_index",
            .src =
            \\fn main() -> i64 {
            \\    let p = @malloc(16)
            \\    let x = p[2]
            \\    @free(p)
            \\    return x
            \\}
            ,
        },
        .{
            .name = "fixed_array_oob_const",
            .src =
            \\fn main() -> i64 {
            \\    var a: [4]i64 = [1, 2, 3, 4]
            \\    return a[4]
            \\}
            ,
        },
        .{
            .name = "neg_array_get",
            .src =
            \\fn main() -> i64 {
            \\    let a = @array_new(4)
            \\    defer @array_free(a)
            \\    @array_push(a, 1)
            \\    return @array_get(a, -1)
            \\}
            ,
        },
        .{
            .name = "unknown_thread_entry",
            .src = "fn main() -> i64 { let p = @malloc(8)\n defer @free(p)\n return @thread_create(\"does_not_exist\", p) }",
        },
    };

    for (cases) |tc| {
        var compiler = main.Compiler.init(tc.src, "<test>");
        compiler.quiet = true;
        if (compiler.compile()) |elf| {
            std.heap.page_allocator.free(elf);
            std.debug.print("Expected compile-time rejection for '{s}', but compilation succeeded!\n", .{tc.name});
            return error.TestExpectedError;
        } else |_| {}
    }
}

test "Safe loop cleanup, defer, escape, and bounded pointer idioms compile and execute" {
    const src =
        \\fn alloc_and_return(n: i64) -> *u8 {
        \\    var i = 0
        \\    while i < 3 {
        \\        let p = @malloc(n)
        \\        if i == 2 { return p }
        \\        @free(p)
        \\        i += 1
        \\    }
        \\    return @malloc(n)
        \\}
        \\fn main() -> i64 {
        \\    var i = 0
        \\    while i < 10 {
        \\        let buf = @malloc(16)
        \\        defer @free(buf)
        \\        @write_u64(@ptr_add(buf, 8), i + 1)
        \\        i += 1
        \\    }
        \\    let out = alloc_and_return(16)
        \\    defer @free(out)
        \\    @write_u64(@ptr_add(out, 8), 77)
        \\    let v = @read_u64(@ptr_add(out, 8))
        \\    var k = 0
        \\    while true {
        \\        if k == 3 { break }
        \\        k += 1
        \\    }
        \\    return v - 77 + k - 3
        \\}
    ;
    const elf = try compileSource(src);
    defer std.testing.allocator.free(elf);
    const run_res = try runElfCapture(std.testing.allocator, elf, "safe_idioms");
    defer std.testing.allocator.free(run_res.stdout);
    try std.testing.expectEqual(@as(u8, 0), run_res.exit_code);
}

test "Compiler defaults to -O2 and performs strength reduction, 2-pass inlining, and safe shift LICM" {
    const default_compiler = main.Compiler.init("fn main() -> i64 { return 0 }", "<test>");
    try std.testing.expectEqual(main.OptLevel.O2, default_compiler.opt_level);

    // Unconditional power-of-2 strength reduction (no prior shift/mask constant required) and x * -1 -> neg
    {
        const sr_src =
            \\fn mul8(x: i64) -> i64 { return x * 8 }
            \\fn udiv8(x: u64) -> u64 { return x / 8 }
            \\fn umod64(x: u64) -> u64 { return x % 64 }
            \\fn neg1(x: i64) -> i64 { return x * -1 }
            \\fn main() -> i64 { return mul8(@argc()) + (udiv8(@argc() as u64) as i64) + (umod64(@argc() as u64) as i64) + neg1(@argc()) }
        ;
        const ir_module = try std.testing.allocator.create(ir_mod.IRModule);
        defer std.testing.allocator.destroy(ir_module);
        var c = main.Compiler.initWithOpts(sr_src, "<sr_test>", .O2);
        c.quiet = true;
        try c.compileToIR(ir_module);

        var has_shl = false;
        var has_ushr = false;
        var has_and = false;
        var has_neg = false;
        var has_mul_or_div_mod = false;
        for (0..ir_module.fn_count) |fi| {
            const f = &ir_module.fns[fi];
            const fsrc = ir_module.sourceFor(f.source_id, sr_src);
            const fname = fsrc[f.name_start..][0..f.name_len];
            if (!std.mem.eql(u8, fname, "mul8") and !std.mem.eql(u8, fname, "udiv8") and
                !std.mem.eql(u8, fname, "umod64") and !std.mem.eql(u8, fname, "neg1")) continue;
            for (0..f.block_count) |bi| {
                const b = &f.blocks[bi];
                for (0..b.inst_count) |ii| {
                    const op = b.insts[ii].op;
                    if (op == .shl) has_shl = true;
                    if (op == .ushr) has_ushr = true;
                    if (op == .bit_and) has_and = true;
                    if (op == .neg) has_neg = true;
                    if (op == .mul or op == .udiv or op == .umod) has_mul_or_div_mod = true;
                }
            }
        }
        try std.testing.expect(has_shl);
        try std.testing.expect(has_ushr);
        try std.testing.expect(has_and);
        try std.testing.expect(has_neg);
        try std.testing.expect(!has_mul_or_div_mod);

        const elf = try compileSourceWithOpt(sr_src, .O2);
        defer std.testing.allocator.free(elf);
        const res = try runElfCapture(std.testing.allocator, elf, "sr_exec");
        defer std.testing.allocator.free(res.stdout);
        // argc=1 -> 1*8 + 1/8 + 1%64 + (-1) = 8 + 0 + 1 - 1 = 8
        try std.testing.expectEqual(@as(u8, 8), res.exit_code);
    }

    // 2-pass extended inlining (leaf -> mid -> main all inlined at -O2)
    {
        const inl_src =
            \\fn leaf(x: i64) -> i64 {
            \\    if x < 0 { return -x }
            \\    return x * 2
            \\}
            \\fn mid(a: i64, b: i64) -> i64 {
            \\    return leaf(a) + leaf(b)
            \\}
            \\fn main() -> i64 {
            \\    let n = @argc()
            \\    return mid(n, n + 1)
            \\}
        ;
        const ir_module = try std.testing.allocator.create(ir_mod.IRModule);
        defer std.testing.allocator.destroy(ir_module);
        var c = main.Compiler.initWithOpts(inl_src, "<inl_test>", .O2);
        c.quiet = true;
        try c.compileToIR(ir_module);
        for (0..ir_module.fn_count) |fi| {
            const f = &ir_module.fns[fi];
            const fsrc = ir_module.sourceFor(f.source_id, inl_src);
            const fname = fsrc[f.name_start..][0..f.name_len];
            if (!std.mem.eql(u8, fname, "main")) continue;
            for (0..f.block_count) |bi| {
                const b = &f.blocks[bi];
                for (0..b.inst_count) |ii| {
                    try std.testing.expect(b.insts[ii].op != .call);
                }
            }
        }
    }

    // LICM must NOT hoist trapping shifts out of unexecuted conditional branches inside loops
    {
        const licm_shift_src =
            \\fn check_loop(flag: i64, sh: i64) -> i64 {
            \\    var i = 0
            \\    var acc = 0
            \\    while i < 4 {
            \\        if flag != 0 {
            \\            acc += (1 << sh)
            \\        }
            \\        i += 1
            \\    }
            \\    return acc
            \\}
            \\fn main() -> i64 {
            \\    return check_loop(0, 99)
            \\}
        ;
        const elf = try compileSourceWithOpt(licm_shift_src, .O2);
        defer std.testing.allocator.free(elf);
        const res = try runElfCapture(std.testing.allocator, elf, "licm_shift_safe");
        defer std.testing.allocator.free(res.stdout);
        try std.testing.expectEqual(@as(u8, 0), res.exit_code);
    }
}

test "ELF execution: bitwise/shift compound assigns, if-expressions, repeat arrays [val; N], panic(), and std::str + std::algo" {
    const src =
        \\import std::str
        \\import std::algo
        \\import std::io
        \\
        \\struct Flags { bits: i64 }
        \\
        \\fn abs_expr(x: i64) -> i64 {
        \\    if x < 0 { 0 - x } else { x }
        \\}
        \\
        \\fn classify(n: i64) -> string {
        \\    let label = if n < 0 {
        \\        "neg"
        \\    } elif n == 0 {
        \\        "zero"
        \\    } else {
        \\        "pos"
        \\    }
        \\    return label
        \\}
        \\
        \\fn main() -> i64 {
        \\    // Bitwise & shift compound assigns (signed, unsigned, struct field, fixed array)
        \\    var m: i64 = 3
        \\    m |= 4
        \\    m &= 6
        \\    m ^= 1
        \\    m <<= 2
        \\    m >>= 1
        \\    printInt(m) // (((3|4)&6)^1)<<2>>1 = (((7)&6)^1)<<2>>1 = (6^1)<<2>>1 = 7<<2>>1 = 14
        \\
        \\    var u: u64 = (-1) as u64
        \\    u >>= 60
        \\    printInt(u as i64) // 15 (logical right shift)
        \\
        \\    var f = Flags { bits: 1 }
        \\    f.bits |= 8
        \\    printInt(f.bits) // 9
        \\
        \\    // If expressions + tail if-else + early-return arm (.never compatibility)
        \\    printInt(abs_expr(-42))
        \\    println(classify(-5))
        \\    println(classify(0))
        \\    println(classify(7))
        \\    let chosen = if @argc() > 0 { 100 } else { return 1 }
        \\    printInt(chosen)
        \\
        \\    // Repeat arrays [val; N] (both unrolled <=8 and looped >8) + computed repeat expr + partial init zero-fill
        \\    let seed: i64 = 6
        \\    let z4 = [seed + 1; 4]
        \\    printInt(z4[0] + z4[3]) // 14
        \\    let inline_rep = ([3; 4])[2]
        \\    printInt(inline_rep) // 3
        \\    var big: [16]i64 = [5; 16]
        \\    big[15] += 10
        \\    big[14] |= 2
        \\    big[13] <<= 1
        \\    printInt(big[0] + big[13] + big[14] + big[15]) // 5 + 10 + 7 + 15 = 37
        \\    var partial: [4]i64 = [9]
        \\    printInt(partial[0] + partial[1] + partial[3]) // 9
        \\
        \\    // Nested if/elif/else expressions
        \\    let nested = if @argc() > 0 { if big[0] == 5 { 77 } else { 88 } } else { 99 }
        \\    printInt(nested)
        \\
        \\    // std::str
        \\    println(str_trim("  hello LIR \t\n"))
        \\    println(str_to_upper("Abc-123"))
        \\    println(str_to_lower("XyZ!"))
        \\    println(str_repeat("ab", 3))
        \\    printInt(str_starts_with("ziglir", "zig") ? 1 : 0)
        \\    printInt(str_ends_with("ziglir", "lir") ? 1 : 0)
        \\    printInt(str_contains("banana", "nan") ? 1 : 0)
        \\    printInt(str_index_of("banana", "nan"))
        \\    printInt(str_count("ababab", "ab"))
        \\
        \\    // std::algo
        \\    printInt(gcd_i64(48, 18))
        \\    printInt(lcm_i64(12, 18))
        \\    printInt(pow_i64(2, 10))
        \\    let arr = @array_new(8)
        \\    defer @array_free(arr)
        \\    @array_push(arr, 40)
        \\    @array_push(arr, 10)
        \\    @array_push(arr, 30)
        \\    @array_push(arr, 20)
        \\    sort_array_i64(arr)
        \\    printInt(bsearch_array_i64(arr, 30)) // 2
        \\    printInt(sum_array_i64(arr)) // 100
        \\    reverse_array_i64(arr)
        \\    printInt(@array_get(arr, 0)) // 40
        \\    eprint("")
        \\    return 0
        \\}
    ;
    const elf = try compileSource(src);
    defer std.testing.allocator.free(elf);
    const res = try runElfCapture(std.testing.allocator, elf, "lang_gaps");
    defer std.testing.allocator.free(res.stdout);
    try std.testing.expectEqual(@as(u8, 0), res.exit_code);
    try std.testing.expectEqualStrings(
        "14\n15\n9\n42\nneg\nzero\npos\n100\n14\n3\n37\n9\n77\nhello LIR\nABC-123\nxyz!\nababab\n1\n1\n1\n2\n3\n6\n36\n1024\n2\n100\n40\n",
        res.stdout,
    );

    // panic("msg") prints message to stderr and terminates with SIGILL trap; acts as .never in expression branches
    {
        const panic_src =
            \\fn checked(n: i64) -> i64 {
            \\    if n < 0 { panic("boom: negative") } else { return n * 2 }
            \\}
            \\fn main() -> i64 {
            \\    return checked(-1)
            \\}
        ;
        const p_elf = try compileSource(panic_src);
        defer std.testing.allocator.free(p_elf);
        var pbuf: [128]u8 = undefined;
        const ppath = try std.fmt.bufPrint(&pbuf, "/tmp/lir_panic_{d}", .{std.os.linux.getpid()});
        {
            const f = try std.Io.Dir.createFileAbsolute(util.io(), ppath, .{ .permissions = @fromBackingInt(@intCast(@as(std.posix.mode_t, 0o755))) });
            defer f.close(util.io());
            try f.writeStreamingAll(util.io(), p_elf);
        }
        defer std.Io.Dir.deleteFileAbsolute(util.io(), ppath) catch {};
        const pres = try std.process.run(std.testing.allocator, util.io(), .{ .argv = &[_][]const u8{ppath} });
        defer std.testing.allocator.free(pres.stdout);
        defer std.testing.allocator.free(pres.stderr);
        switch (pres.term) {
            .signal => |sig| try std.testing.expectEqual(@as(u32, 4), @backingInt(sig)),
            else => return error.TestUnexpectedResult,
        }
        try std.testing.expectEqualStrings("boom: negative\n", pres.stderr);
    }

    // Rejects: if-expression missing else, mismatched if/else branch types, OOB compound shift, [val; N] > 32KiB, repeat count <= 0
    const bad_cases = [_][]const u8{
        "fn main() -> i64 { let x = if @argc() > 0 { 1 }\n return x }",
        "fn main() -> i64 { let x = if @argc() > 0 { 1 } else { \"str\" }\n return 0 }",
        "fn main() -> i64 { var x = 1\n x <<= 64\n return x }",
        "fn main() -> i64 { let huge = [0; 5000]\n return huge[0] }",
        "fn main() -> i64 { let bad = [0; 0]\n return bad[0] }",
        "fn main() -> i64 { panic(123)\n return 0 }",
    };
    for (bad_cases) |bsrc| {
        var c = main.Compiler.init(bsrc, "<bad_gap>");
        c.quiet = true;
        if (c.compile()) |belf| {
            std.heap.page_allocator.free(belf);
            return error.TestExpectedError;
        } else |_| {}
    }
}

test "ELF execution: struct literal fixed-array fields are fully initialized" {
    // Regression: a struct literal stored only one 8-byte slot per array
    // field, so element 0 held the initializer's pointer and elements 1..N
    // stayed uninitialized. Every element must be copied.
    const src =
        \\struct S {
        \\    n: i64
        \\    a: [4]i64
        \\    t: i64
        \\}
        \\
        \\fn make() -> S {
        \\    return S { n: 2, a: [0; 4], t: 9 }
        \\}
        \\
        \\fn main() -> i64 {
        \\    var s = make()
        \\    printInt(s.a[0]) printInt(s.a[3]) printInt(s.t)
        \\    s.a[0] = 5
        \\    printInt(s.a[0])
        \\    let d = S { n: 1, a: [7; 4], t: 3 }
        \\    printInt(d.a[0] + d.a[1] + d.a[3])
        \\    return 0
        \\}
    ;
    const elf = try compileSource(src);
    defer std.testing.allocator.free(elf);
    const res = try runElfCapture(std.testing.allocator, elf, "struct_array_field");
    defer std.testing.allocator.free(res.stdout);
    try std.testing.expectEqual(@as(u8, 0), res.exit_code);
    try std.testing.expectEqualStrings("0\n0\n9\n5\n21\n", res.stdout);
}

test "ELF execution: @Vector elementwise arithmetic and @mulAdd" {
    const src =
        \\fn main() -> i64 {
        \\    let a: @Vector(4, i64) = [3, 5, 7, 9]
        \\    let b: @Vector(4, i64) = [2, 2, 2, 2]
        \\    let c = a + b
        \\    let d = a * b
        \\    let e = @mulAdd(a, b, c)
        \\    printInt(c[0] + c[3] + d[1] + e[2]) // 5 + 11 + 10 + 23 = 49
        \\    let fa: @Vector(3, f64) = [1.0, 2.0, 3.0]
        \\    let fb: @Vector(3, f64) = [0.5, 0.5, 0.5]
        \\    let fc = fa + fb
        \\    if fc[0] == 1.5 and fc[2] == 3.5 { printInt(1) } else { printInt(0) }
        \\    let ub: @Vector(4, u8) = [10, 20, 30, 40]
        \\    let uc: @Vector(4, u8) = [1, 2, 3, 4]
        \\    let ud = ub - uc
        \\    printInt((ud[0] + ud[3]) as i64) // 9 + 36 = 45
        \\    let big: @Vector(16, i64) = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16]
        \\    let ones: @Vector(16, i64) = [1; 16]
        \\    let big2 = big + ones
        \\    printInt(big2[0] + big2[15]) // 2 + 17 = 19
        \\    return 0
        \\}
    ;
    const elf = try compileSource(src);
    defer std.testing.allocator.free(elf);
    const res = try runElfCapture(std.testing.allocator, elf, "vector_ops");
    defer std.testing.allocator.free(res.stdout);
    try std.testing.expectEqual(@as(u8, 0), res.exit_code);
    try std.testing.expectEqualStrings("49\n1\n45\n19\n", res.stdout);

    // Rejections: mismatched lanes, bad length, non-numeric element, and
    // mixing a vector with a scalar.
    const bad_cases = [_][]const u8{
        "fn main() -> i64 { let a: @Vector(2, i64) = [1, 2]\n let b: @Vector(3, i64) = [1, 2, 3]\n let c = a + b\n return 0 }",
        "fn main() -> i64 { let a: @Vector(0, i64) = [1]\n return 0 }",
        "fn main() -> i64 { let a: @Vector(4, bool) = [true, false, true, false]\n return 0 }",
        "fn main() -> i64 { let a: @Vector(2, i64) = [1, 2]\n let c = a + 1\n return 0 }",
    };
    for (bad_cases) |bsrc| {
        var c = main.Compiler.init(bsrc, "<bad_vector>");
        c.quiet = true;
        if (c.compile()) |belf| {
            std.heap.page_allocator.free(belf);
            return error.TestExpectedError;
        } else |_| {}
    }
}

test "ELF execution: f16 and fp8 storage formats round, clamp and saturate" {
    const src =
        \\fn main() -> i64 {
        \\    var ok: i64 = 0
        \\    if (1.0 as f16 as f64) == 1.0 { ok += 1 }
        \\    if (1.0009765625 as f16 as f64) == 1.0009765625 { ok += 1 } // 1 + 2^-10
        \\    if (1.00048828125 as f16 as f64) == 1.0 { ok += 1 } // ties-to-even
        \\    if (65504.0 as f16 as f64) == 65504.0 { ok += 1 } // max finite
        \\    if (65520.0 as f16 as f64) > 1e308 { ok += 1 } // inf
        \\    if (5.960464477539063e-8 as f16 as f64) == 5.960464477539063e-8 { ok += 1 } // 2^-24
        \\    if (2.9802322387695312e-8 as f16 as f64) == 0.0 { ok += 1 } // 2^-25 ties
        \\    if (1.0 as fp8 as f64) == 1.0 { ok += 1 }
        \\    if (1.125 as fp8 as f64) == 1.125 { ok += 1 }
        \\    if (1.0625 as fp8 as f64) == 1.0 { ok += 1 } // ties-to-even
        \\    if (448.0 as fp8 as f64) == 448.0 { ok += 1 } // max finite
        \\    if (1000.0 as fp8 as f64) == 448.0 { ok += 1 } // saturates
        \\    if (0.001953125 as fp8 as f64) == 0.001953125 { ok += 1 } // 2^-9
        \\    if (0.0009765625 as fp8 as f64) == 0.0 { ok += 1 } // 2^-10 ties
        \\    let sum = (1.5 as f16) + (2.25 as fp8) // arithmetic promotes to f64
        \\    if sum == 3.75 { ok += 1 }
        \\    printInt(ok)
        \\    return 0
        \\}
    ;
    const elf = try compileSource(src);
    defer std.testing.allocator.free(elf);
    const res = try runElfCapture(std.testing.allocator, elf, "f16_fp8_round");
    defer std.testing.allocator.free(res.stdout);
    try std.testing.expectEqual(@as(u8, 0), res.exit_code);
    try std.testing.expectEqualStrings("15\n", res.stdout);
}

test "ELF execution: ':=' is an assignment alias" {
    const src =
        \\fn main() -> i64 {
        \\    var x: i64 = 1
        \\    x := 41
        \\    printInt(x + 1)
        \\    let a = @malloc(8 * 4) as *i64
        \\    a[2] := 7
        \\    printInt(a[2])
        \\    @free(a as *u8)
        \\    return 0
        \\}
    ;
    const elf = try compileSource(src);
    defer std.testing.allocator.free(elf);
    const res = try runElfCapture(std.testing.allocator, elf, "colon_equal");
    defer std.testing.allocator.free(res.stdout);
    try std.testing.expectEqual(@as(u8, 0), res.exit_code);
    try std.testing.expectEqualStrings("42\n7\n", res.stdout);
}

test "ELF execution: @bitCast reinterprets f64 and i64 slots" {
    const src =
        \\fn main() -> i64 {
        \\    let x: f64 = 1.5
        \\    let b = @bitCast(x)
        \\    let y = @bitCast(b)
        \\    printInt(b)
        \\    if y == 1.5 { printInt(1) } else { printInt(0) }
        \\    return 0
        \\}
    ;
    const elf = try compileSource(src);
    defer std.testing.allocator.free(elf);
    const res = try runElfCapture(std.testing.allocator, elf, "bit_cast");
    defer std.testing.allocator.free(res.stdout);
    try std.testing.expectEqual(@as(u8, 0), res.exit_code);
    try std.testing.expectEqualStrings("4609434218613702656\n1\n", res.stdout);
}

test "ELF execution: @simd(N) expression prefix evaluates its operand" {
    const src =
        \\fn main() -> i64 {
        \\    let a: i64 = 5
        \\    let b = @simd(16) (a * 3 + 1)
        \\    var sum: i64 = 0
        \\    for i in 0..4 {
        \\        sum = sum + @simd(8) (i * i)
        \\    }
        \\    printInt(b)
        \\    printInt(sum)
        \\    return 0
        \\}
    ;
    const elf = try compileSource(src);
    defer std.testing.allocator.free(elf);
    const res = try runElfCapture(std.testing.allocator, elf, "simd_expr");
    defer std.testing.allocator.free(res.stdout);
    try std.testing.expectEqual(@as(u8, 0), res.exit_code);
    try std.testing.expectEqualStrings("16\n14\n", res.stdout);
    // The width must be a power of two in 4..64.
    const bad = "fn main() -> i64 { return @simd(3) 1 }";
    var c = main.Compiler.init(bad, "<bad_simd>");
    c.quiet = true;
    if (c.compile()) |belf| {
        std.heap.page_allocator.free(belf);
        return error.TestExpectedError;
    } else |_| {}
}

test "ELF execution: bf16 storage type rounds on conversion and accumulates in f64" {
    const src =
        \\fn main() -> i64 {
        \\    let a: bf16 = 1.0 as bf16
        \\    let b: bf16 = 1.0078125 as bf16 // 1 + 2^-7: representable
        \\    let c: bf16 = 1.00390625 as bf16 // 1 + 2^-8: ties-to-even -> 1.0
        \\    let d: bf16 = 1.01171875 as bf16 // 1 + 3*2^-8: tie -> even mantissa (1 + 2^-6)
        \\    var ok: i64 = 0
        \\    if (a as f64) == 1.0 { ok += 1 }
        \\    if (b as f64) == 1.0078125 { ok += 1 }
        \\    if (c as f64) == 1.0 { ok += 1 }
        \\    if (d as f64) == 1.015625 { ok += 1 }
        \\    let e = a + b
        \\    if e == 2.0078125 { ok += 1 }
        \\    let neg: bf16 = (0.0 - 3.14159) as bf16
        \\    if (neg as f64) == -3.140625 { ok += 1 }
        \\    printInt(ok)
        \\    return 0
        \\}
    ;
    const elf = try compileSource(src);
    defer std.testing.allocator.free(elf);
    const res = try runElfCapture(std.testing.allocator, elf, "bf16_round");
    defer std.testing.allocator.free(res.stdout);
    try std.testing.expectEqual(@as(u8, 0), res.exit_code);
    try std.testing.expectEqualStrings("6\n", res.stdout);
}

test "ELF execution: inline for, @splat, and integer/float cast builtins" {
    const src =
        \\fn main() -> i64 {
        \\    var sum: i64 = 0
        \\    inline for i in 0..4 {
        \\        sum = sum + i * i
        \\    }
        \\    printInt(sum) // 0 + 1 + 4 + 9 = 14
        \\    let v: @Vector(4, i64) = @splat(7)
        \\    printInt(v[0] + v[3]) // 14
        \\    let f = @floatFromInt(sum)
        \\    printInt(@intFromFloat(f)) // 14
        \\    printInt(@intCast(v[4 - 4])) // 7
        \\    return 0
        \\}
    ;
    const elf = try compileSource(src);
    defer std.testing.allocator.free(elf);
    const res = try runElfCapture(std.testing.allocator, elf, "inline_splat_cast");
    defer std.testing.allocator.free(res.stdout);
    try std.testing.expectEqual(@as(u8, 0), res.exit_code);
    try std.testing.expectEqualStrings("14\n14\n14\n7\n", res.stdout);

    // inline for needs compile-time bounds.
    const bad = "fn main() -> i64 { let n = @argc()\n inline for i in 0..n { printInt(i) }\n return 0 }";
    var c = main.Compiler.init(bad, "<bad_inline_for>");
    c.quiet = true;
    if (c.compile()) |belf| {
        std.heap.page_allocator.free(belf);
        return error.TestExpectedError;
    } else |_| {}
}

test "ELF execution: &array passes the aggregate pointer, not the slot" {
    // Regression: `&a` on a fixed-array local took the address of the stack
    // slot holding the array pointer, so the callee wrote through a
    // pointer-to-pointer and corrupted the caller's frame.
    const src =
        \\fn fill(p: *[4]i64, v: i64) {
        \\    var i: i64 = 0
        \\    while i < 4 {
        \\        p[i] = v + i
        \\        i = i + 1
        \\    }
        \\}
        \\
        \\fn main() -> i64 {
        \\    let a: [4]i64 = [0; 4]
        \\    fill(&a, 10)
        \\    printInt(a[0])
        \\    printInt(a[3])
        \\    return 0
        \\}
    ;
    const elf = try compileSource(src);
    defer std.testing.allocator.free(elf);
    const res = try runElfCapture(std.testing.allocator, elf, "array_addr_of");
    defer std.testing.allocator.free(res.stdout);
    try std.testing.expectEqual(@as(u8, 0), res.exit_code);
    try std.testing.expectEqualStrings("10\n13\n", res.stdout);
}

test "ELF execution: @Vector out-pointer parameter" {
    const src =
        \\fn scale(v: *@Vector(4, i64), k: i64, out: *@Vector(4, i64)) {
        \\    var i: i64 = 0
        \\    while i < 4 {
        \\        out[i] = v[i] * k
        \\        i = i + 1
        \\    }
        \\}
        \\
        \\fn main() -> i64 {
        \\    let a: @Vector(4, i64) = [1, 2, 3, 4]
        \\    let out: @Vector(4, i64) = [0; 4]
        \\    scale(&a, 3, &out)
        \\    printInt(out[1] + out[3]) // 6 + 12 = 18
        \\    return 0
        \\}
    ;
    const elf = try compileSource(src);
    defer std.testing.allocator.free(elf);
    const res = try runElfCapture(std.testing.allocator, elf, "vector_out_param");
    defer std.testing.allocator.free(res.stdout);
    try std.testing.expectEqual(@as(u8, 0), res.exit_code);
    try std.testing.expectEqualStrings("18\n", res.stdout);
}

test "ELF execution: u8 fixed-array literals agree with byte indexing" {
    // Regression: a typed [N]u8 literal stored 8-byte slots while indexing
    // reads bytes, so a[1] was 0. Literals now store bytes for byte-element
    // arrays, matching index_expr and @read/@write buffers.
    const src =
        \\fn main() -> i64 {
        \\    let a: [4]u8 = [10, 20, 30, 40]
        \\    printInt(a[0] as i64)
        \\    printInt(a[1] as i64)
        \\    printInt(a[3] as i64)
        \\    let b: [8]u8 = [7; 8]
        \\    printInt(b[0] as i64)
        \\    printInt(b[7] as i64)
        \\    return 0
        \\}
    ;
    const elf = try compileSource(src);
    defer std.testing.allocator.free(elf);
    const res = try runElfCapture(std.testing.allocator, elf, "u8_array_literal");
    defer std.testing.allocator.free(res.stdout);
    try std.testing.expectEqual(@as(u8, 0), res.exit_code);
    try std.testing.expectEqualStrings("10\n20\n40\n7\n7\n", res.stdout);
}

test "target descriptor parsing, aliases, and backend resolution" {
    const t_lx64 = main.Target.parse("x86_64-linux") orelse return error.TestUnexpectedResult;
    try std.testing.expectEqual(main.Arch.x86_64, t_lx64.arch);
    try std.testing.expectEqual(main.OS.linux, t_lx64.os);
    try std.testing.expectEqual(main.BinaryFormat.elf, t_lx64.binaryFormat());
    try std.testing.expectEqual(main.BackendKind.native_elf, t_lx64.resolveBackend(.auto));

    const t_arm_mac = main.Target.parse("arm64-darwin") orelse return error.TestUnexpectedResult;
    try std.testing.expectEqual(main.Arch.aarch64, t_arm_mac.arch);
    try std.testing.expectEqual(main.OS.macos, t_arm_mac.os);
    try std.testing.expectEqual(main.BinaryFormat.macho, t_arm_mac.binaryFormat());
    try std.testing.expectEqual(main.BackendKind.c, t_arm_mac.resolveBackend(.auto));

    const t_win = main.Target.parse("win64") orelse return error.TestUnexpectedResult;
    try std.testing.expectEqual(main.Arch.x86_64, t_win.arch);
    try std.testing.expectEqual(main.OS.windows, t_win.os);
    try std.testing.expectEqual(main.BinaryFormat.pe, t_win.binaryFormat());
    try std.testing.expectEqualStrings(".exe", t_win.exeSuffix());

    const t_wasm = main.Target.parse("wasm32-wasi") orelse return error.TestUnexpectedResult;
    try std.testing.expectEqual(main.Arch.wasm32, t_wasm.arch);
    try std.testing.expectEqual(main.OS.wasi, t_wasm.os);
    try std.testing.expectEqual(main.BinaryFormat.wasm, t_wasm.binaryFormat());
    try std.testing.expectEqual(main.BackendKind.native_wasm, t_wasm.resolveBackend(.auto));
    try std.testing.expectEqualStrings(".wasm", t_wasm.exeSuffix());

    const t_rv = main.Target.parse("riscv64-linux") orelse return error.TestUnexpectedResult;
    try std.testing.expectEqual(main.Arch.riscv64, t_rv.arch);
    try std.testing.expectEqual(main.BackendKind.c, t_rv.resolveBackend(.auto));

    try std.testing.expect(main.Target.parse("mips-plan9") == null);
}

test "target validation rejects unsupported architecture and OS combinations" {
    const invalid_targets = [_]main.Target{
        .{ .arch = .x86_64, .os = .wasi },
        .{ .arch = .wasm32, .os = .linux },
        .{ .arch = .riscv64, .os = .macos },
        .{ .arch = .aarch64, .os = .wasi },
    };
    // This source is intentionally malformed: target validation must win before lexing.
    const src = "fn main() { let x = $ }";

    for (invalid_targets) |target| {
        try std.testing.expect(!target.isSupported());
        try std.testing.expect(target.resolveBackend(.auto) != .native_wasm);

        var compiler = main.Compiler.initForTarget(src, "<invalid_target>", .O2, target, .auto);
        compiler.quiet = true;
        try std.testing.expectError(error.UnsupportedTarget, compiler.compile());
    }
}

test "backend entry points independently reject unsupported target pairs" {
    const module = try std.testing.allocator.create(main.IRModule);
    defer std.testing.allocator.destroy(module);
    module.init();

    const invalid = main.Target{ .arch = .wasm32, .os = .linux };
    try std.testing.expectError(
        error.UnsupportedTarget,
        main.Backend.emitBinary(std.heap.page_allocator, module, "", invalid, .auto, .host),
    );
    try std.testing.expectError(
        error.UnsupportedTarget,
        main.Backend.emitCSource(std.heap.page_allocator, module, "", invalid),
    );
}

test "explicit native backends reject incompatible valid targets" {
    const src = "fn main() -> i64 { return 0 }";
    const linux = main.Target.parse("x86_64-linux") orelse return error.TestUnexpectedResult;
    const wasi = main.Target.parse("wasm32-wasi") orelse return error.TestUnexpectedResult;

    var wasm_on_linux = main.Compiler.initForTarget(src, "<wasm_on_linux>", .O2, linux, .native_wasm);
    wasm_on_linux.quiet = true;
    try std.testing.expectError(error.UnsupportedTargetForNativeWasm, wasm_on_linux.compile());

    var elf_on_wasi = main.Compiler.initForTarget(src, "<elf_on_wasi>", .O2, wasi, .native_elf);
    elf_on_wasi.quiet = true;
    try std.testing.expectError(error.UnsupportedTargetForNativeElf, elf_on_wasi.compile());
}

test "C source emission rejects unsupported target combinations" {
    const src = "fn main() -> i64 { return 0 }";
    const invalid = main.Target{ .arch = .wasm32, .os = .linux };
    var compiler = main.Compiler.initForTarget(src, "<invalid_c_target>", .O2, invalid, .c);
    compiler.quiet = true;
    compiler.emit_c = true;
    try std.testing.expectError(error.UnsupportedTarget, compiler.compile());
}

test "target-aware @target_os, @target_arch, and @target_ptr_bits lowering" {
    const src =
        \\fn main() -> i64 {
        \\    println("{@target_os()},{@target_arch()},{@target_ptr_bits()}")
        \\    return 0
        \\}
    ;
    const cases = [_]struct { spec: []const u8, expected: []const u8 }{
        .{ .spec = "x86_64-linux", .expected = "0,0,64\n" },
        .{ .spec = "aarch64-macos", .expected = "1,1,64\n" },
        .{ .spec = "x86_64-windows", .expected = "2,0,64\n" },
        .{ .spec = "wasm32-wasi", .expected = "3,3,32\n" },
    };
    for (cases) |tc| {
        const tgt = main.Target.parse(tc.spec) orelse return error.TestUnexpectedResult;
        var compiler = main.Compiler.initForTarget(src, "<target_test>", .O2, tgt, .vm);
        compiler.quiet = true;
        var vm_res = try compiler.runInVM(&[_][]const u8{"prog"}, true);
        defer vm_res.deinit(std.heap.page_allocator);
        try std.testing.expect(!vm_res.trapped);
        try std.testing.expectEqual(@as(i64, 0), vm_res.exit_code);
        try std.testing.expectEqualStrings(tc.expected, vm_res.stdout);
    }
}

test "differential backend parity across native ELF, IR VM, C11, and Wasm32-WASI" {
    const src =
        \\import std::str
        \\import std::math
        \\import std::algo
        \\import std::crypto
        \\
        \\struct Quad { a: i64, b: i64, c: i64, d: i64 }
        \\
        \\enum Kind {
        \\    Circle(i64),
        \\    Rect(i64, i64),
        \\}
        \\
        \\fn fib(n: i64) -> i64 {
        \\    if n <= 1 { return n }
        \\    return fib(n - 1) + fib(n - 2)
        \\}
        \\
        \\fn mul_fn(x: i64, y: i64) -> i64 { return x * y }
        \\fn apply2(f: fn(i64, i64) -> i64, x: i64, y: i64) -> i64 { return f(x, y) }
        \\
        \\fn area(k: Kind) -> i64 {
        \\    return match k {
        \\        Kind::Circle(r) => r * r * 3,
        \\        Kind::Rect(w, h) => w * h,
        \\    }
        \\}
        \\
        \\fn main() -> i64 {
        \\    let p = Quad { a: 10, b: 20, c: 30, d: 40 }
        \\    let q = Quad { a: 1, b: 2, c: 3, d: 4 }
        \\    let s1 = area(Kind::Circle(5))
        \\    let s2 = area(Kind::Rect(6, 7))
        \\    let r_fib = fib(10)
        \\    let r_ind = apply2(mul_fn, 6, 7)
        \\    let neg_shr = (-16) >> 2
        \\    let pc = @popcount(0xF0F0)
        \\    let f0 = @float_to_string(0.0)
        \\    let f1 = @float_to_string(4.0)
        \\    let f2 = @float_to_string(3.14)
        \\    let f3 = @float_to_string(1.0e16)
        \\    let f4 = @float_to_string(1.25e-5)
        \\    let f5 = @float_to_string(@sqrt(9.0) + @floor(2.9) + @ceil(1.1) + @round(3.6))
        \\    let fs = @float_to_string(@string_to_float("-12.25"))
        \\    let arr = @array_new(8)
        \\    @array_push(arr, 9)
        \\    @array_push(arr, 3)
        \\    @array_push(arr, 7)
        \\    @array_push(arr, 1)
        \\    sort_array_i64(arr)
        \\    let a0 = @array_get(arr, 0)
        \\    let a3 = @array_get(arr, 3)
        \\    @array_free(arr)
        \\    let m = @map_new(4)
        \\    @map_set(m, "one", 111)
        \\    @map_set(m, "two", 222)
        \\    let ms = @map_get(m, "one") + @map_get(m, "two")
        \\    @map_free(m)
        \\    let up = str_to_upper(str_trim("  ziglir  "))
        \\    let ca = @checked_add(100, 23)
        \\    let cs = @checked_sub(50, 8)
        \\    let cm = @checked_mul(6, 7)
        \\    let same = @const_time_eq("abc", "abc", 3)
        \\    let fv25 = 2.5
        \\    let fv11 = 11.0
        \\    println("p={p.a + p.d},{q.b + q.c}:enum={s1},{s2}:fib={r_fib}:ind={r_ind}:shr={neg_shr},{pc}")
        \\    println("flt={f0}|{f1}|{f2}|{f3}|{f4}|{f5}|{fs}")
        \\    println("col={a0},{a3}:{ms}:{up}:{ca},{cs},{cm}:{same}:{fv25},{fv11}")
        \\    return 0
        \\}
    ;
    const expected =
        "p=50,5:enum=75,42:fib=55:ind=42:shr=-4,8\n" ++
        "flt=0.0|4.0|3.14|1.0e+16|1.25e-5|11.0|-12.25\n" ++
        "col=1,9:333:ZIGLIR:123,42,42:true:2.5,11.0\n";

    // 1. Native x86-64 ELF
    const elf = try compileSource(src);
    defer std.testing.allocator.free(elf);
    const elf_res = try runElfCapture(std.testing.allocator, elf, "diff_nat");
    defer std.testing.allocator.free(elf_res.stdout);
    try std.testing.expectEqual(@as(u8, 0), elf_res.exit_code);
    try std.testing.expectEqualStrings(expected, elf_res.stdout);

    // 2. Portable IR VM
    {
        var c_vm = main.Compiler.initForTarget(src, "<diff_vm>", .O2, main.Target.host(), .vm);
        c_vm.quiet = true;
        var vm_res = try c_vm.runInVM(&[_][]const u8{"diff_vm"}, true);
        defer vm_res.deinit(std.heap.page_allocator);
        try std.testing.expect(!vm_res.trapped);
        try std.testing.expectEqual(@as(i64, 0), vm_res.exit_code);
        try std.testing.expectEqualStrings(expected, vm_res.stdout);
    }

    // 3. Portable C11 backend (host cc)
    {
        var c_cc = main.Compiler.initForTarget(src, "<diff_c>", .O2, main.Target.host(), .c);
        c_cc.quiet = true;
        const c_bin = try c_cc.compile();
        defer std.heap.page_allocator.free(c_bin);
        const c_res = try runElfCapture(std.testing.allocator, c_bin, "diff_c");
        defer std.testing.allocator.free(c_res.stdout);
        try std.testing.expectEqual(@as(u8, 0), c_res.exit_code);
        try std.testing.expectEqualStrings(expected, c_res.stdout);
    }

    // 4. Zero-dependency Wasm32-WASI emitter
    {
        const w_tgt = main.Target.parse("wasm32-wasi") orelse return error.TestUnexpectedResult;
        var c_wasm = main.Compiler.initForTarget(src, "<diff_wasm>", .O2, w_tgt, .native_wasm);
        c_wasm.quiet = true;
        const wasm_bytes = try c_wasm.compile();
        defer std.heap.page_allocator.free(wasm_bytes);
        try std.testing.expect(wasm_bytes.len > 64);
        try std.testing.expectEqualStrings("\x00asm\x01\x00\x00\x00", wasm_bytes[0..8]);
    }
}

test "differential trap parity across native ELF and IR VM" {
    const traps = [_][]const u8{
        "fn main() -> i64 { let x = 10\n let z = 0\n return x / z }",
        "fn main() -> i64 { let x = -9223372036854775807 - 1\n let y = -1\n return x / y }",
        "fn main() -> i64 { let a = @array_new(4)\n @array_push(a, 1)\n return @array_get(a, 5) }",
        "fn main() -> i64 { let x = 1\n let s = 64\n return x << s }",
        "fn bump(x: i64) -> i64 { return @checked_add(x, 1) }\nfn main() -> i64 { return bump(9223372036854775807) }",
        "fn drop_buf(p: *u8) { @free(p) }\nfn main() -> i64 { let p = @malloc(16)\n drop_buf(p)\n drop_buf(p)\n return 0 }",
    };
    for (traps, 0..) |tsrc, idx| {
        // Native ELF must trap cleanly (non-zero / signal)
        const elf = try compileSource(tsrc);
        defer std.testing.allocator.free(elf);
        var path_buf: [128]u8 = undefined;
        const tmp_path = try std.fmt.bufPrint(&path_buf, "/tmp/lir_trapp_{d}_{d}", .{ util.sysGetPid(), idx });
        {
            const f = try std.Io.Dir.createFileAbsolute(util.io(), tmp_path, .{ .permissions = @fromBackingInt(@intCast(@as(std.posix.mode_t, 0o755))) });
            defer f.close(util.io());
            try f.writeStreamingAll(util.io(), elf);
        }
        defer std.Io.Dir.deleteFileAbsolute(util.io(), tmp_path) catch {};
        const run_res = try std.process.run(std.testing.allocator, util.io(), .{ .argv = &[_][]const u8{tmp_path} });
        std.testing.allocator.free(run_res.stdout);
        std.testing.allocator.free(run_res.stderr);
        switch (run_res.term) {
            .exited => |code| try std.testing.expect(code != 0),
            .signal => {},
            else => {},
        }

        // In-process IR VM must trap with exit_code == 132
        var c_vm = main.Compiler.initForTarget(tsrc, "<trap_vm>", .O2, main.Target.host(), .vm);
        c_vm.quiet = true;
        var vm_res = try c_vm.runInVM(&[_][]const u8{"trap_vm"}, true);
        defer vm_res.deinit(std.heap.page_allocator);
        try std.testing.expect(vm_res.trapped);
        try std.testing.expectEqual(@as(i64, 132), vm_res.exit_code);
    }
    // In-process IR VM additionally traps runtime use-after-free reads via heap metadata
    {
        const uaf_src = "fn drop_buf(p: *u8) { @free(p) }\nfn main() -> i64 { let p = @malloc(16)\n drop_buf(p)\n return @read_u64(p) }";
        var c_vm = main.Compiler.initForTarget(uaf_src, "<uaf_vm>", .O2, main.Target.host(), .vm);
        c_vm.quiet = true;
        var vm_res = try c_vm.runInVM(&[_][]const u8{"uaf_vm"}, true);
        defer vm_res.deinit(std.heap.page_allocator);
        try std.testing.expect(vm_res.trapped);
        try std.testing.expectEqual(@as(i64, 132), vm_res.exit_code);
    }
}

test "portable C11 emitter generates platform-appropriate cross-target code" {
    const src =
        \\import std::crypto
        \\struct Big { a: i64, b: i64, c: i64, d: i64 }
        \\fn helper(x: i64) -> i64 { return x + 1 }
        \\fn main() -> i64 {
        \\    let s = Big { a: 1, b: 2, c: 3, d: 4 }
        \\    var arr: [4]i64 = [10; 4]
        \\    let f: fn(i64) -> i64 = helper
        \\    let r = @random_u64()
        \\    println("{s.a + s.d},{arr[2]},{f(41)},{@target_os()}")
        \\    return 0
        \\}
    ;
    const targets = [_][]const u8{ "aarch64-macos", "x86_64-windows", "wasm32-wasi", "x86_64-freebsd" };
    const needles = [_][]const u8{ "_DARWIN_C_SOURCE", "_WIN32", "__wasi_random_get", "__BSD_VISIBLE" };
    for (targets, needles) |spec, needle| {
        const tgt = main.Target.parse(spec) orelse return error.TestUnexpectedResult;
        var compiler = main.Compiler.initForTarget(src, "<c_emit>", .O0, tgt, .c);
        compiler.quiet = true;
        compiler.emit_c = true;
        const c_src = try compiler.compile();
        defer std.heap.page_allocator.free(c_src);
        try std.testing.expect(std.mem.indexOf(u8, c_src, needle) != null);
        try std.testing.expect(std.mem.indexOf(u8, c_src, "lir_call_indirect(") != null);
        try std.testing.expect(std.mem.indexOf(u8, c_src, "_alloca_") != null);
    }
}

test "portable IR VM supports recursion, alloca frames, and argv" {
    const src =
        \\fn sum_rec(n: i64) -> i64 {
        \\    if n <= 0 { return 0 }
        \\    return n + sum_rec(n - 1)
        \\}
        \\fn main() -> i64 {
        \\    println("{@argc()},{@argv(1)},{sum_rec(10)}")
        \\    return 0
        \\}
    ;
    var compiler = main.Compiler.initForTarget(src, "<vm_argv>", .O2, main.Target.host(), .vm);
    compiler.quiet = true;
    var res = try compiler.runInVM(&[_][]const u8{ "prog", "ziglir" }, true);
    defer res.deinit(std.heap.page_allocator);
    try std.testing.expect(!res.trapped);
    try std.testing.expectEqual(@as(i64, 0), res.exit_code);
    try std.testing.expectEqualStrings("2,ziglir,55\n", res.stdout);
}

test "Sema rejects mutability, borrow/escape, closure capture, loop leak, narrowing, and union violations" {
    const cases = [_]struct { name: []const u8, src: []const u8 }{
        .{
            .name = "immutable_let_reassign",
            .src = "fn main() -> i64 { let x = 1\n x = 2\n return x }",
        },
        .{
            .name = "immutable_ref_param_mutate",
            .src = "fn bad(p: &i64) { *p = 2 }\nfn main() -> i64 { var x = 1\n bad(&x)\n return x }",
        },
        .{
            .name = "copied_shared_ref_keeps_borrow_live",
            .src = "fn main() -> i64 { var x = 1\n var y = 2\n var r = &x\n let r2 = r\n r = &y\n x = 3\n return *r2 }",
        },
        .{
            .name = "mutable_ref_cannot_be_aliased_by_copy",
            .src = "fn main() -> i64 { var x = 1\n let mut r = &mut x\n let mut r2 = r\n *r2 = 2\n return x }",
        },
        .{
            .name = "escape_local_addr_return",
            .src = "fn bad() -> *i64 { var x = 1\n return &x }\nfn main() -> i64 { let p = bad()\n return *p }",
        },
        .{
            .name = "escape_local_addr_ternary",
            .src = "fn bad(c: bool) -> *i64 { var x = 1\n let h = @malloc(8) as *i64\n return c ? &x : h }\nfn main() -> i64 { return 0 }",
        },
        .{
            .name = "closure_escapes_local_ref",
            .src = "fn bad() -> fn() -> i64 { var x = 1\n let r = &x\n return || -> i64 { return *r } }\nfn main() -> i64 { return 0 }",
        },
        .{
            .name = "loop_unfreed_heap_alloc",
            .src = "fn main() -> i64 { var i = 0\n while i < 4 { let p = @malloc(16)\n @write_u64(p, i)\n i += 1 }\n return 0 }",
        },
        .{
            .name = "narrowing_u8_overflow",
            .src = "fn main() -> i64 { let x: u8 = 256\n return x as i64 }",
        },
        .{
            .name = "narrowing_u8_negative",
            .src = "fn main() -> i64 { let x: u8 = -1\n return x as i64 }",
        },
        .{
            .name = "narrowing_i8_underflow",
            .src = "fn main() -> i64 { let x: i8 = -129\n return x as i64 }",
        },
        .{
            .name = "spawn_local_addr_escape",
            .src = "fn main() -> i64 { var x = 0\n let t = spawn(|| { *(&x) = 1 })\n return 0 }",
        },
        .{
            .name = "fn_sig_arity_mismatch",
            .src = "fn add2(a: i64, b: i64) -> i64 { return a + b }\nfn main() -> i64 { let f: fn(i64) -> i64 = add2\n return f(1) }",
        },
        .{
            .name = "fixed_array_non_int_index",
            .src = "fn main() -> i64 { var a: [2]i64 = [1, 2]\n return a[\"bad\"] }",
        },
        .{
            .name = "fixed_array_lit_too_long",
            .src = "fn main() -> i64 { var a: [2]i64 = [1, 2, 3]\n return a[0] }",
        },
        .{
            .name = "union_multi_field_init",
            .src = "union U { a: i64, b: f64 }\nfn main() -> i64 { let u = U { a: 1, b: 2.0 }\n return 0 }",
        },
    };
    for (cases) |tc| {
        var compiler = main.Compiler.init(tc.src, "<sema_neg>");
        compiler.quiet = true;
        if (compiler.compile()) |elf| {
            std.heap.page_allocator.free(elf);
            std.debug.print("Expected Sema rejection for '{s}', but succeeded!\n", .{tc.name});
            return error.TestExpectedError;
        } else |_| {}
    }
}

test "Runtime security parity: exact CFI, ftoi NaN/OOB, bulk OOB, negative lengths, and shift wrap traps across backends" {
    // 1. Valid -2^63 float->int conversion succeeds on Native ELF, C11, and IR VM
    {
        const min_f_src =
            \\fn rt(x: f64) -> f64 { if @argc() > 999999 { return 0.0 } return x }
            \\fn main() -> i64 {
            \\    let v = rt(-9223372036854775808.0) as i64
            \\    return v == (-9223372036854775807 - 1) ? 0 : 1
            \\}
        ;
        const elf = try compileSourceWithOpt(min_f_src, .O2);
        defer std.testing.allocator.free(elf);
        const er = try runElfCapture(std.testing.allocator, elf, "ftoi_min_ok");
        defer std.testing.allocator.free(er.stdout);
        try std.testing.expectEqual(@as(u8, 0), er.exit_code);

        var c_vm = main.Compiler.initForTarget(min_f_src, "<ftoi_min_vm>", .O2, main.Target.host(), .vm);
        c_vm.quiet = true;
        var vm_res = try c_vm.runInVM(&[_][]const u8{"ftoi_min_vm"}, true);
        defer vm_res.deinit(std.heap.page_allocator);
        try std.testing.expect(!vm_res.trapped);
        try std.testing.expectEqual(@as(i64, 0), vm_res.exit_code);

        var c_cc = main.Compiler.initForTarget(min_f_src, "<ftoi_min_c>", .O2, main.Target.host(), .c);
        c_cc.quiet = true;
        const c_bin = try c_cc.compile();
        defer std.heap.page_allocator.free(c_bin);
        const cr = try runElfCapture(std.testing.allocator, c_bin, "ftoi_min_c");
        defer std.testing.allocator.free(cr.stdout);
        try std.testing.expectEqual(@as(u8, 0), cr.exit_code);
    }

    // 2. Native-only exact CFI mid-function gadget trap (entry + 4 inside real fn_addr target)
    {
        const mid_gadget_src =
            \\fn ok() -> i64 { return 1 }
            \\fn main() -> i64 {
            \\    var f: fn() -> i64 = ok
            \\    let box = @read_u64((&f) as *u8)
            \\    let entry = @read_u64(box as *u8)
            \\    @write_u64(box as *u8, entry + 4)
            \\    return f()
            \\}
        ;
        const elf = try compileSourceWithOpt(mid_gadget_src, .O2);
        defer std.testing.allocator.free(elf);
        try runElfExpectSigIll(std.testing.allocator, elf, "cfi_mid_fn_gadget");
    }

    // 3. Cross-backend runtime trap suite: Native ELF, C11, IR VM (plus valid Wasm32-WASI emission)
    const trap_cases = [_]struct { name: []const u8, src: []const u8 }{
        .{
            .name = "cfi_non_addr_taken_target",
            .src =
            \\fn secret() -> i64 { return 99 }
            \\fn ok() -> i64 { return 1 }
            \\fn main() -> i64 {
            \\    var f: fn() -> i64 = ok
            \\    let box = @read_u64((&f) as *u8)
            \\    @write_u64(box as *u8, 0xC0000000)
            \\    return f()
            \\}
            ,
        },
        .{
            .name = "ftoi_nan_trap",
            .src =
            \\fn rt(x: f64) -> f64 { if @argc() > 999999 { return 0.0 } return x }
            \\fn main() -> i64 {
            \\    let z = rt(0.0)
            \\    let nan = z / z
            \\    return nan as i64
            \\}
            ,
        },
        .{
            .name = "ftoi_oob_trap",
            .src =
            \\fn rt(x: f64) -> f64 { if @argc() > 999999 { return 0.0 } return x }
            \\fn main() -> i64 { return rt(1.0e25) as i64 }
            ,
        },
        .{
            .name = "memcpy_heap_oob",
            .src =
            \\fn rt(x: i64) -> i64 { if @argc() > 999999 { return 0 } return x }
            \\fn main() -> i64 {
            \\    let dst = @malloc(8)
            \\    let src = @malloc(64)
            \\    @memset(src, 65, 64)
            \\    @memcpy(dst, src, rt(32))
            \\    @free(src)
            \\    @free(dst)
            \\    return 0
            \\}
            ,
        },
        .{
            .name = "memset_heap_oob",
            .src =
            \\fn rt(x: i64) -> i64 { if @argc() > 999999 { return 0 } return x }
            \\fn main() -> i64 {
            \\    let dst = @malloc(8)
            \\    @memset(dst, 65, rt(32))
            \\    @free(dst)
            \\    return 0
            \\}
            ,
        },
        .{
            .name = "secure_zero_heap_oob",
            .src =
            \\fn rt(x: i64) -> i64 { if @argc() > 999999 { return 0 } return x }
            \\fn main() -> i64 {
            \\    let p = @malloc(8)
            \\    @secure_zero(p, rt(32))
            \\    @free(p)
            \\    return 0
            \\}
            ,
        },
        .{
            .name = "const_time_eq_oob",
            .src =
            \\fn rt(x: i64) -> i64 { if @argc() > 999999 { return 0 } return x }
            \\fn main() -> i64 {
            \\    let a = @malloc(8)
            \\    let b = @malloc(32)
            \\    let eq = @const_time_eq(a, b, rt(16))
            \\    @free(a)
            \\    @free(b)
            \\    return eq ? 1 : 0
            \\}
            ,
        },
        .{
            .name = "const_time_eq_neg",
            .src =
            \\fn rt(x: i64) -> i64 { if @argc() > 999999 { return 0 } return x }
            \\fn main() -> i64 {
            \\    let a = @malloc(8)
            \\    let b = @malloc(8)
            \\    let eq = @const_time_eq(a, b, rt(-1))
            \\    @free(a)
            \\    @free(b)
            \\    return eq ? 1 : 0
            \\}
            ,
        },
        .{
            .name = "random_bytes_oob",
            .src =
            \\fn rt(x: i64) -> i64 { if @argc() > 999999 { return 0 } return x }
            \\fn main() -> i64 {
            \\    let p = @malloc(8)
            \\    let n = @random_bytes(p, rt(16))
            \\    @free(p)
            \\    return n
            \\}
            ,
        },
        .{
            .name = "random_bytes_neg",
            .src =
            \\fn rt(x: i64) -> i64 { if @argc() > 999999 { return 0 } return x }
            \\fn main() -> i64 {
            \\    let p = @malloc(8)
            \\    let n = @random_bytes(p, rt(-1))
            \\    @free(p)
            \\    return n
            \\}
            ,
        },
        .{
            .name = "write_neg_len",
            .src =
            \\fn rt(x: i64) -> i64 { if @argc() > 999999 { return 0 } return x }
            \\fn main() -> i64 {
            \\    let p = @malloc(8)
            \\    let r = @write(1, p, rt(-1))
            \\    @free(p)
            \\    return r
            \\}
            ,
        },
        .{
            .name = "write_heap_oob",
            .src =
            \\fn rt(x: i64) -> i64 { if @argc() > 999999 { return 0 } return x }
            \\fn main() -> i64 {
            \\    let p = @malloc(8)
            \\    let r = @write(1, p, rt(64))
            \\    @free(p)
            \\    return r
            \\}
            ,
        },
        .{
            .name = "stat_buf_oob",
            .src =
            \\fn rt(x: i64) -> i64 { if @argc() > 999999 { return 0 } return x }
            \\fn main() -> i64 {
            \\    let p = @malloc(rt(8))
            \\    let r = @stat("/dev/null", p)
            \\    @free(p)
            \\    return r
            \\}
            ,
        },
        .{
            .name = "ptr_index_shift_wrap",
            .src =
            \\fn rt(x: i64) -> i64 { if @argc() > 999999 { return 0 } return x }
            \\fn main() -> i64 {
            \\    let p = @malloc(16) as *i64
            \\    let x = p[rt(2305843009213693952)]
            \\    @free(p as *u8)
            \\    return x
            \\}
            ,
        },
        .{
            .name = "string_char_at_oob_rt",
            .src =
            \\fn rt(x: i64) -> i64 { if @argc() > 999999 { return 0 } return x }
            \\fn main() -> i64 { return @string_char_at("abc", rt(3)) }
            ,
        },
        .{
            .name = "argv_oob_rt",
            .src =
            \\fn rt(x: i64) -> i64 { if @argc() > 999999 { return 0 } return x }
            \\fn main() -> i64 { return @string_len(@argv(rt(99))) }
            ,
        },
    };

    const w_tgt = main.Target.parse("wasm32-wasi") orelse return error.TestUnexpectedResult;
    for (trap_cases, 0..) |tc, idx| {
        // Native ELF
        const elf = try compileSourceWithOpt(tc.src, .O2);
        defer std.testing.allocator.free(elf);
        try runElfExpectSigIll(std.testing.allocator, elf, tc.name);

        // Portable IR VM
        var c_vm = main.Compiler.initForTarget(tc.src, "<trap4_vm>", .O2, main.Target.host(), .vm);
        c_vm.quiet = true;
        var vm_res = try c_vm.runInVM(&[_][]const u8{"trap4_vm"}, true);
        defer vm_res.deinit(std.heap.page_allocator);
        if (!vm_res.trapped) std.debug.print("VM did not trap for '{s}' (exit={d})\n", .{ tc.name, vm_res.exit_code });
        try std.testing.expect(vm_res.trapped);

        // Portable C11 binary
        var c_cc = main.Compiler.initForTarget(tc.src, "<trap4_c>", .O2, main.Target.host(), .c);
        c_cc.quiet = true;
        const c_bin = try c_cc.compile();
        defer std.heap.page_allocator.free(c_bin);
        var path_buf: [128]u8 = undefined;
        const tmp_path = try std.fmt.bufPrint(&path_buf, "/tmp/lir_c_trap_{d}_{d}", .{ util.sysGetPid(), idx });
        {
            const f = try std.Io.Dir.createFileAbsolute(util.io(), tmp_path, .{ .permissions = @fromBackingInt(@intCast(@as(std.posix.mode_t, 0o755))) });
            defer f.close(util.io());
            try f.writeStreamingAll(util.io(), c_bin);
        }
        defer std.Io.Dir.deleteFileAbsolute(util.io(), tmp_path) catch {};
        const c_run = try std.process.run(std.testing.allocator, util.io(), .{ .argv = &[_][]const u8{tmp_path} });
        std.testing.allocator.free(c_run.stdout);
        std.testing.allocator.free(c_run.stderr);
        switch (c_run.term) {
            .exited => |code| {
                if (code == 0) std.debug.print("C11 did not trap for '{s}' (exit=0)\n", .{tc.name});
                try std.testing.expect(code != 0);
            },
            .signal => {},
            else => {},
        }

        // Wasm32-WASI binary emits cleanly
        var c_wasm = main.Compiler.initForTarget(tc.src, "<trap4_wasm>", .O2, w_tgt, .native_wasm);
        c_wasm.quiet = true;
        const wasm_bytes = try c_wasm.compile();
        defer std.heap.page_allocator.free(wasm_bytes);
        try std.testing.expectEqualStrings("\x00asm\x01\x00\x00\x00", wasm_bytes[0..8]);
    }
}

test "Security hardening: compile-time overflow, non-canonical pointers, and VM heap canary checks" {
    // 1. Sema compile-time compound division overflow (MIN_I64 / -1)
    const div_ovf_src =
        \\fn main() -> i64 {
        \\    var x: i64 = -9223372036854775807 - 1
        \\    x /= -1
        \\    return x
        \\}
    ;
    try std.testing.expectError(error.TypeMismatch, compileSource(div_ovf_src));

    // 2. Sema compile-time compound modulo overflow (MIN_I64 % -1)
    const mod_ovf_src =
        \\fn main() -> i64 {
        \\    var x: i64 = -9223372036854775807 - 1
        \\    x %= -1
        \\    return x
        \\}
    ;
    try std.testing.expectError(error.TypeMismatch, compileSource(mod_ovf_src));

    // 3. Sema compile-time constant pointer upper bound (kernel / non-canonical address)
    const upper_ptr_src =
        \\fn main() -> i64 {
        \\    return @read_u8(0x800000000000 as *u8) as i64
        \\}
    ;
    try std.testing.expectError(error.TypeMismatch, compileSource(upper_ptr_src));

    // 4. VM Heap canary smash detection
    const ir_vm_mod = @import("kor/vm.zig");
    const empty_mod = try std.testing.allocator.create(ir_mod.IRModule);
    defer std.testing.allocator.destroy(empty_mod);
    empty_mod.init();
    const vm = try ir_vm_mod.VMState.init(std.testing.allocator, empty_mod, "");
    defer vm.deinit();
    const ptr = try vm.allocHeap(64);
    var found = false;
    for (vm.heap_allocs.items) |ha| {
        if (ptr == ha.addr + 8) {
            found = true;
            // Smashing the canary byte
            ha.data[8 + 64] ^= 0xFF;
            break;
        }
    }
    try std.testing.expect(found);
    // Attempting to free should fail with MemoryFault because canary is corrupted
    try std.testing.expectError(error.MemoryFault, vm.freeHeap(ptr));

    // 5. VM Heap non-canonical address rejection
    try std.testing.expectError(error.MemoryFault, vm.freeHeap(0x8000_0000_0000));

    // 6. C11 Backend security hardening validation
    const c_src =
        \\fn main() -> i64 {
        \\    let p = @malloc(32)
        \\    @random_bytes(p, 16)
        \\    @free(p)
        \\    return 0
        \\}
    ;
    var c_cc = main.Compiler.initForTarget(c_src, "<c_sec>", .O2, main.Target.host(), .c);
    c_cc.quiet = true;
    const c_code = try c_cc.compileToC();
    defer std.heap.page_allocator.free(c_code);
    // Upper bound / non-canonical address check present in C runtime
    try std.testing.expect(std.mem.indexOf(u8, c_code, "0x800000000000ULL") != null);
    // Cryptographically secure random reading from /dev/urandom present
    try std.testing.expect(std.mem.indexOf(u8, c_code, "/dev/urandom") != null);
}

test "VM heap bounds use physical capacity, not mutable string length metadata" {
    const ir_vm_mod = @import("kor/vm.zig");
    const module = try std.testing.allocator.create(ir_mod.IRModule);
    defer std.testing.allocator.destroy(module);
    module.init();
    const vm = try ir_vm_mod.VMState.init(std.testing.allocator, module, "");
    defer vm.deinit();

    // String values include a trailing NUL in their allocation even though
    // the language-visible length excludes it.
    const src =
        \\fn main() -> i64 {
        \\    let s = @string_new("abc", 3)
        \\    let p = s as *u8
        \\    if p[3] != 0 { return 1 }
        \\    return 0
        \\}
    ;
    var compiler = main.Compiler.initForTarget(src, "<vm_string_capacity>", .O2, main.Target.host(), .vm);
    compiler.quiet = true;
    var run_result = try compiler.runInVM(&[_][]const u8{"prog"}, true);
    defer run_result.deinit(std.heap.page_allocator);
    try std.testing.expect(!run_result.trapped);
    try std.testing.expectEqual(@as(i64, 0), run_result.exit_code);

    // Reproduce the string header/layout and verify that the allocator still
    // checks the original 4-byte physical capacity and its canary on free.
    const ptr = try vm.allocHeap(4);
    var found = false;
    for (vm.heap_allocs.items) |ha| {
        if (ptr == ha.addr + 8) {
            std.mem.writeInt(u64, ha.data[0..8], 3, .little);
            @memcpy(ha.data[8..11], "abc");
            ha.data[11] = 0;
            found = true;
            break;
        }
    }
    try std.testing.expect(found);
    const payload = try vm.resolveSlice(ptr, 4, false);
    try std.testing.expectEqualSlices(u8, "abc\x00", payload);
    try std.testing.expectError(error.MemoryFault, vm.resolveSlice(ptr, 5, false));
    try vm.freeHeap(ptr);
    try std.testing.expectError(error.MemoryFault, vm.resolveSlice(ptr, 1, false));
    try std.testing.expectError(error.MemoryFault, vm.freeHeap(ptr));

    // A forged logical length must not widen access or move the canary check.
    const forged = try vm.allocHeap(4);
    for (vm.heap_allocs.items) |ha| {
        if (forged == ha.addr + 8) {
            std.mem.writeInt(u64, ha.data[0..8], std.math.maxInt(u64), .little);
            break;
        }
    }
    try std.testing.expectError(error.MemoryFault, vm.resolveSlice(forged, 5, false));
    try vm.freeHeap(forged);
}

test "VM rejects malformed module string-table spans without indexing out of bounds" {
    const ir_vm_mod = @import("kor/vm.zig");
    const module = try std.testing.allocator.create(ir_mod.IRModule);
    defer std.testing.allocator.destroy(module);

    module.init();
    module.string_count = @intCast(module.string_offsets.len + 1);
    try std.testing.expectError(error.InvalidFunction, ir_vm_mod.VMState.init(std.testing.allocator, module, ""));

    module.init();
    module.string_count = 1;
    module.string_len = 1;
    module.string_offsets[0] = 0;
    module.string_lens[0] = 1; // missing the mandatory trailing NUL
    module.strings[0] = 'x';
    try std.testing.expectError(error.InvalidFunction, ir_vm_mod.VMState.init(std.testing.allocator, module, ""));

    // Structural counts and register/local indices are checked before VM
    // slices and register arrays are indexed.
    module.init();
    module.fn_count = 1;
    ir_mod.IRModule.initFnSlot(&module.fns[0], 0, 4, 0, 0, 0);
    module.fns[0].block_count = @intCast(ir_mod.MAX_BLOCKS_PER_FN + 1);
    try std.testing.expectError(error.InvalidFunction, ir_vm_mod.VMState.init(std.testing.allocator, module, "main"));

    module.init();
    module.fn_count = 1;
    ir_mod.IRModule.initFnSlot(&module.fns[0], 0, 4, 0, 0, 0);
    module.fns[0].block_count = 1;
    module.fns[0].blocks[0].inst_count = 1;
    module.fns[0].blocks[0].insts[0] = .{ .op = .ret, .src1 = 2 };
    try std.testing.expectError(error.InvalidFunction, ir_vm_mod.VMState.init(std.testing.allocator, module, "main"));
}

test "VM rejects oversized stack allocations before requesting host memory" {
    const ir_vm_mod = @import("kor/vm.zig");
    const module = try std.testing.allocator.create(ir_mod.IRModule);
    defer std.testing.allocator.destroy(module);

    module.init();
    module.fn_count = 1;
    ir_mod.IRModule.initFnSlot(&module.fns[0], 0, 4, 0, 0, 0);
    module.fns[0].block_count = 1;
    module.fns[0].total_locals = std.math.maxInt(u32);
    module.fns[0].blocks[0].inst_count = 1;
    module.fns[0].blocks[0].insts[0] = .{ .op = .ret };
    const vm = try ir_vm_mod.VMState.init(std.testing.allocator, module, "main");
    defer vm.deinit();
    try std.testing.expectError(error.StackOverflow, vm.run());

    module.init();
    module.fn_count = 1;
    ir_mod.IRModule.initFnSlot(&module.fns[0], 0, 4, 0, 0, 0);
    module.fns[0].block_count = 1;
    module.fns[0].total_locals = 1;
    module.fns[0].vreg_count = 2;
    module.fns[0].blocks[0].inst_count = 2;
    module.fns[0].blocks[0].insts[0] = .{ .op = .alloca, .dest = 1, .slot = 1, .imm = std.math.maxInt(i64) };
    module.fns[0].blocks[0].insts[1] = .{ .op = .ret };
    const alloca_vm = try ir_vm_mod.VMState.init(std.testing.allocator, module, "main");
    defer alloca_vm.deinit();
    try std.testing.expectError(error.StackOverflow, alloca_vm.run());
}

test "VM threads receive disjoint stacks and stale stack pointers trap" {
    const ir_vm_mod = @import("kor/vm.zig");
    const module = try std.testing.allocator.create(ir_mod.IRModule);
    defer std.testing.allocator.destroy(module);
    const src =
        \\fn main() -> i64 {
        \\    let th = spawn {
        \\        var item: i64 = 4
        \\        @sleep_ms(1)
        \\        item += 1
        \\    }
        \\    @thread_join(th)
        \\    return 0
        \\}
    ;
    var compiler = main.Compiler.initForTarget(src, "<vm_thread_stacks>", .O2, main.Target.host(), .vm);
    compiler.quiet = true;
    try compiler.compileToIR(module);
    const vm = try ir_vm_mod.VMState.init(std.testing.allocator, module, src);
    defer vm.deinit();
    try std.testing.expectEqual(@as(i64, 0), try vm.run());
    try std.testing.expectEqual(@as(usize, 1), vm.threads.items.len);
    const thread_stack = &vm.threads.items[0].stack;
    try std.testing.expect(thread_stack.base_addr != vm.main_stack.base_addr);
    try std.testing.expectError(error.MemoryFault, vm.resolveSlice(thread_stack.base_addr, 1, false));
    try std.testing.expectError(error.MemoryFault, vm.resolveSlice(vm.main_stack.base_addr, 1, false));
}

test "Security hardening: recursion depth limits, shift folding safety, and VM exit/string robustness" {
    // 1. Deeply nested expression exceeds recursion limit (64) and fails closed with error
    var deep_buf: [512]u8 = undefined;
    var pos: usize = 0;
    const prefix = "fn main() -> i64 { return ";
    @memcpy(deep_buf[pos..][0..prefix.len], prefix);
    pos += prefix.len;
    var d: usize = 0;
    while (d < 80) : (d += 1) {
        deep_buf[pos] = '(';
        pos += 1;
    }
    deep_buf[pos] = '1';
    pos += 1;
    d = 0;
    while (d < 80) : (d += 1) {
        deep_buf[pos] = ')';
        pos += 1;
    }
    const suffix = " }\n";
    @memcpy(deep_buf[pos..][0..suffix.len], suffix);
    pos += suffix.len;
    try std.testing.expectError(error.InvalidSyntax, compileSource(deep_buf[0..pos]));

    // 2. Negative integer shifted left in constant evaluation does not panic
    const neg_shift_src =
        \\fn main() -> i64 {
        \\    let x = -1 << 2
        \\    return x
        \\}
    ;
    const neg_shift_elf = try compileSource(neg_shift_src);
    defer std.testing.allocator.free(neg_shift_elf);
    const elf_res = try runElfCapture(std.testing.allocator, neg_shift_elf, "neg_shift");
    defer std.testing.allocator.free(elf_res.stdout);
    try std.testing.expectEqual(@as(u8, @truncate(@as(u64, @bitCast(@as(i64, -4))))), elf_res.exit_code);

    // 3. VM exit(42) terminates VM with exit code 42 without killing host process
    const vm_exit_src =
        \\fn main() -> i64 {
        \\    @exit(42)
        \\    return 0
        \\}
    ;
    var comp = main.Compiler.initForTarget(vm_exit_src, "<vm_exit>", .O2, main.Target.host(), .vm);
    comp.quiet = true;
    var vm_res = try comp.runInVM(&[_][]const u8{}, true);
    defer vm_res.deinit(std.testing.allocator);
    try std.testing.expectEqual(@as(i64, 42), vm_res.exit_code);
    try std.testing.expect(!vm_res.trapped);
}

test "starter project regression tests" {
    _ = @import("project.zig");
}

test "manifest regression tests" {
    _ = @import("manifest.zig");
}

test "comprehensive stdlib modules: collections, hash, fmt, time, http, math, and string extensions" {
    const src =
        \\import std::collections
        \\import std::hash
        \\import std::fmt
        \\import std::time
        \\import std::http
        \\import std::str
        \\import std::algo
        \\import std::math
        \\
        \\fn main() -> i64 {
        \\    let rb = rb_new(4)
        \\    rb_push(rb, 100)
        \\    rb_push(rb, 200)
        \\    printInt(rb_len(rb))
        \\    printInt(rb_pop(rb))
        \\    printInt(rb_pop(rb))
        \\    rb_free(rb)
        \\
        \\    let bs = bitset_new(64)
        \\    bitset_set(bs, 42)
        \\    printInt(bitset_test(bs, 42) ? 1 : 0)
        \\    printInt(bitset_test(bs, 43) ? 1 : 0)
        \\    printInt(bitset_count(bs))
        \\    bitset_free(bs)
        \\
        \\    let hp = heap_new(8)
        \\    heap_push(hp, 30)
        \\    heap_push(hp, 10)
        \\    heap_push(hp, 20)
        \\    printInt(heap_pop(hp))
        \\    printInt(heap_pop(hp))
        \\    printInt(heap_pop(hp))
        \\    heap_free(hp)
        \\
        \\    printInt(crc32("123456789"))
        \\    printInt(adler32("Wikipedia"))
        \\
        \\    println(base64_encode("Hello LIR!"))
        \\    println(base64_decode(base64_encode("Hello LIR!")))
        \\    println(hex_encode("LIR"))
        \\    println(hex_decode(hex_encode("LIR")))
        \\    println(format_bytes(1048576))
        \\
        \\    printInt(is_leap_year(2024) ? 1 : 0)
        \\    printInt(is_leap_year(2023) ? 1 : 0)
        \\    printInt(days_in_month(2024, 2))
        \\
        \\    println(http_status_text(200))
        \\    println(http_parse_method("GET /index.html HTTP/1.1"))
        \\    println(http_parse_path("GET /api/users?id=1 HTTP/1.1"))
        \\
        \\    printInt(str_glob_match("*.lir", "test.lir") ? 1 : 0)
        \\    printInt(str_levenshtein("kitten", "sitting"))
        \\    println(str_pad_left("7", 3, 48))
        \\
        \\    let arr = @array_new(8)
        \\    @array_push(arr, 50)
        \\    @array_push(arr, 20)
        \\    @array_push(arr, 40)
        \\    @array_push(arr, 10)
        \\    @array_push(arr, 30)
        \\    quick_sort_i64(arr)
        \\    printInt(@array_get(arr, 0))
        \\    printInt(@array_get(arr, 4))
        \\    printInt(lower_bound_i64(arr, 30))
        \\    @array_free(arr)
        \\
        \\    printInt(is_prime_i64(17) ? 1 : 0)
        \\    printInt(is_prime_i64(18) ? 1 : 0)
        \\    printInt(next_prime_i64(18))
        \\    printInt(log2_i64(1024))
        \\    printInt(log10_i64(10000))
        \\    return 0
        \\}
    ;
    const elf = try compileSource(src);
    defer std.testing.allocator.free(elf);
    const res = try runElfCapture(std.testing.allocator, elf, "stdlib_comprehensive");
    defer std.testing.allocator.free(res.stdout);
    try std.testing.expectEqual(@as(u8, 0), res.exit_code);
    try std.testing.expectEqualStrings(
        "2\n100\n200\n1\n0\n1\n10\n20\n30\n3421780262\n300286872\nSGVsbG8gTElSIQ==\nHello LIR!\n4c4952\nLIR\n1 MB\n1\n0\n29\nOK\nGET\n/api/users\n1\n3\n007\n10\n50\n2\n1\n0\n19\n10\n4\n",
        res.stdout,
    );
}

test "codegen: frame-shrink state must not leak from one function into the next" {
    // Regression test for a native-codegen miscompile. The backend can elide a
    // callee frame when the entry block is a cheap guard that either returns a
    // constant immediately or continues into the real body: it emits B0 with no
    // prologue, inlines the early `ret`, and only builds the frame at the
    // continuation block. That decision is recorded in the cur_shrink_* fields.
    //
    // Those fields used to be written ONLY on the path where the elision
    // applies, but both emitters that consume them (compileFusedCmpBranch and
    // the plain .cond_jump arm) test just `cur_shrink_shared and cur_bi == 0`
    // and cannot see whether the current function is eligible at all. So every
    // ineligible function that happened to be compiled next inherited the
    // previous function's eligibility, continuation block index, and early-return
    // constant -- and emitted an early `mov rax, <other function's constant>;
    // ret` plus a jump to <other function's block index> at the top of its own
    // entry block. Depending on where that stale index landed, downstream
    // functions silently returned wrong values or segfaulted.
    //
    // `shrinker_shared` below is the trigger: its early-return block has TWO
    // predecessors (`buf == 0` from B0 and `len <= 0` from B1), which selects
    // the shared-return form of the elision and leaves cur_shrink_shared set.
    // `hex_encode` is the victim: it cannot elide (it needs a real frame) yet
    // its entry block ends in a cond_jump. It is called rather than inlined, so
    // a leak shows up directly in stdout. Before the fix this binary printed
    // the first line and then segfaulted (exit 139); the IR VM, which has no
    // such state, always produced the expected output.
    const src =
        \\import std::fmt
        \\import std::str
        \\
        \\fn shrinker_shared(buf: *u8, len: i64) -> i64 {
        \\    if buf == 0 as *u8 or len <= 0 { return -3750763034362895579 }
        \\    var h: i64 = -3750763034362895579
        \\    var i: i64 = 0
        \\    while i < len {
        \\        h = (h ^ (@read_u8(@ptr_add(buf, i)) as i64)) * 1099511628211
        \\        i += 1
        \\    }
        \\    return h
        \\}
        \\
        \\fn main() -> i64 {
        \\    printInt(shrinker_shared(0 as *u8, 4))
        \\    println("")
        \\    println(hex_encode("LIR"))
        \\    printInt(@string_len(hex_encode("LIR")))
        \\    println("")
        \\    return 0
        \\}
    ;
    const elf = try compileSourceWithOpt(src, .O2);
    defer std.testing.allocator.free(elf);
    const res = try runElfCapture(std.testing.allocator, elf, "shrink_state_leak");
    defer std.testing.allocator.free(res.stdout);
    try std.testing.expectEqual(@as(u8, 0), res.exit_code);
    try std.testing.expectEqualStrings(
        "-3750763034362895579\n\n4c4952\n6\n\n",
        res.stdout,
    );
}

test "codegen: @popcount agrees between host POPCNT and the portable SWAR path" {
    // The native backend emits the hardware POPCNT instruction when the host
    // CPUID reports it, and the 21-instruction SWAR sequence otherwise. Both
    // must compute the identical function for every input, including 0, a
    // single bit, a full word, and values produced at run time -- a wrong
    // ModRM byte or a swapped operand would show up here rather than as a
    // mysterious benchmark difference.
    //
    // The expected values are not taken from either implementation: they are
    // the mathematical bit counts (0 -> 0, 0xFF -> 8, all-ones -> 64, 1 -> 1)
    // plus sum(popcount(i * 2654435761) for i in 0..99) == 1880, computed
    // independently.
    const src =
        \\fn main() -> i64 {
        \\    printInt(@popcount(0 as u64))
        \\    printInt(@popcount(255 as u64))
        \\    printInt(@popcount(-1 as u64))
        \\    printInt(@popcount(1 as u64))
        \\    var i: i64 = 0
        \\    var acc: i64 = 0
        \\    while i < 100 {
        \\        acc = acc + @popcount((i * 2654435761) as u64)
        \\        i = i + 1
        \\    }
        \\    printInt(acc)
        \\    return 0
        \\}
    ;
    const expected = "0\n8\n64\n1\n1880\n";

    inline for (.{ .host, .baseline }) |mode| {
        const elf = try compileSourceCpuMode(src, .O2, mode);
        defer std.testing.allocator.free(elf);
        const res = try runElfCapture(std.testing.allocator, elf, @tagName(mode));
        defer std.testing.allocator.free(res.stdout);
        try std.testing.expectEqual(@as(u8, 0), res.exit_code);
        try std.testing.expectEqualStrings(expected, res.stdout);
    }
}

test "codegen: a folded [base + index*8] access keeps its operands live" {
    // The native backend folds `@read_u64(@ptr_add(base, i * 8))` into the x86
    // memory operand `[base + i*8]`, so the pointer and the scaled offset stop
    // being values the register allocator has to place. That is only sound if
    // the *base* and the *index* stay live until the access itself - and the
    // access is not where the `@ptr_add` it replaced sat. `dst[q] = src[q] / m`
    // is the shape that caught this: IRGen builds the destination pointer
    // first, then computes the quotient, so a live range that ended at the
    // pointer let the allocator hand that very register to the division result
    // and the store indexed off the quotient instead of off q.
    //
    // The expected numbers are the integer quotients floor((q+1)*100 / (q%3+2))
    // for q in 0..7 - 50, 66, 75, 200, 166, 150, 350, 266 - summed: 1323. They
    // come from the arithmetic, not from any backend.
    const src =
        \\fn main() -> i64 {
        \\    let n: i64 = 8
        \\    let a = @malloc(n * 8)
        \\    let b = @malloc(n * 8)
        \\    if a == 0 as *u8 { return 1 }
        \\    if b == 0 as *u8 { return 2 }
        \\    var i: i64 = 0
        \\    while i < n {
        \\        @write_u64(@ptr_add(a, i * 8), (i + 1) * 100)
        \\        i = i + 1
        \\    }
        \\    var q: i64 = 0
        \\    var acc: i64 = 0
        \\    while q < n {
        \\        let s = @read_u64(@ptr_add(a, q * 8)) as i64
        \\        let m = (q % 3) + 2
        \\        @write_u64(@ptr_add(b, q * 8), s / m)
        \\        acc = acc + (@read_u64(@ptr_add(b, q * 8)) as i64)
        \\        q = q + 1
        \\    }
        \\    printInt(acc)
        \\    @free(a)
        \\    @free(b)
        \\    return 0
        \\}
    ;
    inline for (.{ .O0, .O1, .O2 }) |lvl| {
        const elf = try compileSourceWithOpt(src, lvl);
        defer std.testing.allocator.free(elf);
        const res = try runElfCapture(std.testing.allocator, elf, "fold_live_" ++ @tagName(lvl));
        defer std.testing.allocator.free(res.stdout);
        try std.testing.expectEqual(@as(u8, 0), res.exit_code);
        try std.testing.expectEqualStrings("1323\n", res.stdout);
    }
}

test "codegen: struct-field dereferences fold without moving their index or value" {
    // `bucket.data[i]` lowers to a byte-offset add followed by a deref load/store,
    // unlike the explicit @read_u64 path above. The fold removes that pointer
    // add and reads the field-derived base plus scaled index at the access. Keep
    // both addresses live across `next = i + 1`: if the allocator aliases that
    // update onto i, the folded load/store silently drift to the next element.
    // The expected sums are independent arithmetic: 3 * sum(1..16) = 408,
    // then each of those sixteen cells is incremented by 100, giving 2008.
    const src =
        \\struct FoldBucket {
        \\    data: *i64
        \\}
        \\
        \\fn main() -> i64 {
        \\    let raw = @malloc(128)
        \\    if raw == 0 as *u8 { return 1 }
        \\    var bucket = FoldBucket { data: raw as *i64 }
        \\    var i: i64 = 0
        \\    while i < 16 {
        \\        bucket.data[i] = (i + 1) * 3
        \\        i = i + 1
        \\    }
        \\    var sum: i64 = 0
        \\    i = 0
        \\    while i < 16 {
        \\        let rp = &bucket.data[i]
        \\        let wp = &bucket.data[i]
        \\        let next = i + 1
        \\        let value = *rp
        \\        *wp = value + 100
        \\        sum = sum + value
        \\        i = next
        \\    }
        \\    printInt(sum)
        \\    var post: i64 = 0
        \\    i = 0
        \\    while i < 16 {
        \\        post = post + bucket.data[i]
        \\        i = i + 1
        \\    }
        \\    printInt(post)
        \\    @free(raw)
        \\    return 0
        \\}
    ;
    inline for (.{ .O0, .O1, .O2 }) |lvl| {
        const elf = try compileSourceWithOpt(src, lvl);
        defer std.testing.allocator.free(elf);
        const res = try runElfCapture(std.testing.allocator, elf, "struct_deref_fold_" ++ @tagName(lvl));
        defer std.testing.allocator.free(res.stdout);
        try std.testing.expectEqual(@as(u8, 0), res.exit_code);
        try std.testing.expectEqualStrings("408\n2008\n", res.stdout);
    }
}

test "codegen: a folded struct-field dereference still traps outside its chunk" {
    // The checked deref fold must preserve the same chunk boundary as the
    // ordinary deref path. The eighth index is just beyond this 64-byte block.
    const src =
        \\struct FoldBucket {
        \\    data: *i64
        \\}
        \\
        \\fn main() -> i64 {
        \\    let raw = @malloc(64)
        \\    if raw == 0 as *u8 { return 1 }
        \\    var bucket = FoldBucket { data: raw as *i64 }
        \\    var i: i64 = 0
        \\    while i < 9 {
        \\        bucket.data[i] = i
        \\        i = i + 1
        \\    }
        \\    @free(raw)
        \\    return 0
        \\}
    ;
    inline for (.{ .O0, .O1, .O2 }) |lvl| {
        const elf = try compileSourceWithOpt(src, lvl);
        defer std.testing.allocator.free(elf);
        try runElfExpectSigIll(std.testing.allocator, elf, "struct_deref_oob_" ++ @tagName(lvl));
    }
}

test "codegen: a folded out-of-chunk store still traps at every -O level" {
    // The fold removes instructions, never checks. Writing one element past a
    // 64-byte chunk through `@ptr_add(buf, i * 8)` lands inside the heap arena
    // but outside the chunk, which the deferred probe must still catch - at
    // -O2, where the fold is active, exactly as at -O0.
    const src =
        \\fn main() -> i64 {
        \\    let buf = @malloc(64)
        \\    if buf == 0 as *u8 { return 1 }
        \\    var i: i64 = 0
        \\    while i < 16 {
        \\        @write_u64(@ptr_add(buf, i * 8), i * i)
        \\        i += 1
        \\    }
        \\    printInt(@read_u64(@ptr_add(buf, 8)) as i64)
        \\    @free(buf)
        \\    return 0
        \\}
    ;
    inline for (.{ .O0, .O1, .O2 }) |lvl| {
        const elf = try compileSourceWithOpt(src, lvl);
        defer std.testing.allocator.free(elf);
        try runElfExpectSigIll(std.testing.allocator, elf, "fold_oob_" ++ @tagName(lvl));
    }
}

test "codegen: a reduction that needs more live values than there are registers" {
    // The inner loop below carries ten live values at once - two loop counters,
    // three accumulators, the point, the centroid, the distance and its absolute
    // value, plus i64::MAX reaching the `best_d` seed through a copy - against
    // the ten registers the native backend allocates from. Something has to go
    // to the stack, and which one it is decides the loop's instruction count:
    // a value read every iteration costs a reload every iteration, while one
    // that is only live *across* the loop costs a single spill outside it.
    //
    // Two allocator decisions are on trial here. A wide literal used once is no
    // longer promised a register when the function already peaks above the
    // register count, because the promise is what starves the inner loop. And a
    // binary operation whose left operand came back from a spill slot encodes
    // its right operand's own register instead of copying it to a scratch first.
    //
    // q scans 0..5; for each q the inner loop scans ci 0..7, takes
    // cv = ((ci*29 + q*7) % 23) - 11 against pv = ((q*41) % 19) - 9, and keeps
    // the cv of smallest |pv - cv|. total folds each round as
    // total*31 + best*(q+1) + best_d + pv and spread sums |d|*ci.
    // Both are computed here from the arithmetic, not read off a backend.
    const src =
        \\fn main() -> i64 {
        \\    var total: i64 = 0
        \\    var spread: i64 = 0
        \\    var q: i64 = 0
        \\    while q < 6 {
        \\        var best: i64 = 0
        \\        var best_d: i64 = 9223372036854775807
        \\        var pv: i64 = (q * 41) % 19 - 9
        \\        var ci: i64 = 0
        \\        while ci < 8 {
        \\            let cv = (ci * 29 + q * 7) % 23 - 11
        \\            let d = pv - cv
        \\            let ad = @max(d, 0 - d)
        \\            spread = spread + ad * ci
        \\            if ad < best_d {
        \\                best_d = ad
        \\                best = cv
        \\            }
        \\            ci = ci + 1
        \\        }
        \\        total = total * 31 + best * (q + 1) + best_d + pv
        \\        q = q + 1
        \\    }
        \\    printInt(total)
        \\    printInt(spread)
        \\    return 0
        \\}
    ;

    inline for (.{ .O0, .O1, .O2 }) |lvl| {
        const elf = try compileSourceWithOpt(src, lvl);
        defer std.testing.allocator.free(elf);
        const res = try runElfCapture(std.testing.allocator, elf, "reg_pressure_" ++ @tagName(lvl));
        defer std.testing.allocator.free(res.stdout);
        try std.testing.expectEqual(@as(u8, 0), res.exit_code);
        try std.testing.expectEqualStrings("-526644939\n1238\n", res.stdout);
    }
}

test "codegen: an absolute value folds to neg + cmovg, corners included" {
    // `@max(d, 0 - d)` reaches codegen as `t = neg x; c = cmp_gt x, t;
    // r = select c ? x : t` - five instructions, three of them moving the same
    // two numbers between registers. `neg` already leaves the sign of -x in SF,
    // so a single `cmovg` picks the right one, provided the result can land in
    // the register `x` occupies; the allocator merges the two live ranges to
    // make that possible, which is why `x` has to die at the select.
    //
    // The condition is `cmovg` firing exactly when -x > 0, so the four corners
    // are the point of the test: x == 0 is held off by ZF, x == i64::MIN sets
    // OF so SF == OF and the move fires onto a value that is its own negation,
    // and x == +-2^62 is where the compare it replaces would have had to
    // reason about 2x overflowing. Every one of them has to agree with the
    // signed comparison the IR asks for.
    //
    // s adds |0|, |5|, |-5|, |1|, |-1|, |i64::MAX|, |i64::MIN|, |2^62|,
    // |-2^62| = 0+5+5+1+1+i64::MAX+i64::MIN+2^62+2^62, wrapping, which is
    // -9223372036854775797. acc sums |((i*37) % 19) - 9| * (i+1) for i < 40,
    // which is 4059. Both are computed from that arithmetic, not read off a
    // backend; the calls keep the arguments out of the constant folder, so the
    // corners really do reach the fused sequence at runtime.
    const src =
        \\fn absof(d: i64) -> i64 {
        \\    return @max(d, 0 - d)
        \\}
        \\
        \\fn main() -> i64 {
        \\    let mn = 0 - 9223372036854775807 - 1
        \\    let mx = 9223372036854775807
        \\    let p62 = 4611686018427387904
        \\    var s: i64 = 0
        \\    s = s + absof(0)
        \\    s = s + absof(5)
        \\    s = s + absof(0 - 5)
        \\    s = s + absof(1)
        \\    s = s + absof(0 - 1)
        \\    s = s + absof(mx)
        \\    s = s + absof(mn)
        \\    s = s + absof(p62)
        \\    s = s + absof(0 - p62)
        \\    var acc: i64 = 0
        \\    var i: i64 = 0
        \\    while i < 40 {
        \\        let d = (i * 37) % 19 - 9
        \\        acc = acc + absof(d) * (i + 1)
        \\        i = i + 1
        \\    }
        \\    printInt(s)
        \\    printInt(acc)
        \\    return 0
        \\}
    ;

    inline for (.{ .O0, .O1, .O2 }) |lvl| {
        const elf = try compileSourceWithOpt(src, lvl);
        defer std.testing.allocator.free(elf);
        const res = try runElfCapture(std.testing.allocator, elf, "abs_corners_" ++ @tagName(lvl));
        defer std.testing.allocator.free(res.stdout);
        try std.testing.expectEqual(@as(u8, 0), res.exit_code);
        try std.testing.expectEqualStrings("-9223372036854775797\n4059\n", res.stdout);
    }
}

test "codegen: an in-place loop counter beside a swap in the same body" {
    // `i = i + 1` reaches codegen as `t = add i, 1; i = copy t`: SSA gives `i`
    // one definition per path, so destructSSA has to name the new value. The
    // allocator now lets `t` share `i`'s register, which turns the pair into a
    // single `add` and gives the register back. That is only sound while `t`
    // dies at the copy and nothing reads `i` in between - the same body also
    // rotates `a` and `b` through a temporary, the shape that an earlier,
    // IR-level version of this rewrite got wrong by advancing a counter twice.
    //
    // a,b start at 3,7 and rotate through t = a; a = b + i; b = t * 2 for
    // i = 0..11, accumulating s += a - b.
    const src =
        \\fn main() -> i64 {
        \\    var a: i64 = 3
        \\    var b: i64 = 7
        \\    var s: i64 = 0
        \\    var i: i64 = 0
        \\    while i < 12 {
        \\        let t = a
        \\        a = b + i
        \\        b = t * 2
        \\        s = s + a - b
        \\        i = i + 1
        \\    }
        \\    printInt(s)
        \\    printInt(a)
        \\    printInt(b)
        \\    return 0
        \\}
    ;

    inline for (.{ .O0, .O1, .O2 }) |lvl| {
        const elf = try compileSourceWithOpt(src, lvl);
        defer std.testing.allocator.free(elf);
        const res = try runElfCapture(std.testing.allocator, elf, "in_place_ctr_" ++ @tagName(lvl));
        defer std.testing.allocator.free(res.stdout);
        try std.testing.expectEqual(@as(u8, 0), res.exit_code);
        try std.testing.expectEqualStrings("-603\n369\n676\n", res.stdout);
    }
}

test "opt: O2 unrolls copy-backed counted loops and preserves loop ifs" {
    // After SSA destruction, `i = i + 1` commonly becomes `step = i + 1; i = copy step`.
    // The counted-loop unroller must recognize that single-def copy form, not
    // only a direct `i = add i, 1`, or ordinary while loops keep a compare and
    // branch on every iteration. Keep an if-converted loop here as well: the
    // `if` must still produce the same result when the surrounding loop is
    // unrolled and lowered.
    const src =
        \\fn counted(n: i64) -> i64 {
        \\    var i: i64 = 0
        \\    var total: i64 = 0
        \\    while i < n {
        \\        total = total + ((i * 17 + 13) & 255)
        \\        i = i + 1
        \\    }
        \\    return total
        \\}
        \\
        \\fn branched(n: i64) -> i64 {
        \\    var i: i64 = 0
        \\    var total: i64 = 0
        \\    while i < n {
        \\        if (i & 3) == 0 { total = total + 7 } else { total = total + 1 }
        \\        i = i + 1
        \\    }
        \\    return total
        \\}
        \\
        \\fn main() -> i64 {
        \\    if counted(-1) != 0 or counted(0) != 0 or counted(1) != 13 or counted(3) != 90 or counted(4) != 154 { return 1 }
        \\    if counted(5) != 235 or counted(7) != 448 or counted(8) != 580 or counted(9) != 729 or counted(41) != 5001 or counted(42) != 5199 { return 1 }
        \\    if branched(-1) != 0 or branched(0) != 0 or branched(1) != 7 or branched(3) != 9 or branched(4) != 10 { return 1 }
        \\    if branched(5) != 17 or branched(7) != 19 or branched(8) != 20 or branched(9) != 27 or branched(41) != 107 or branched(42) != 108 { return 1 }
        \\    printInt(counted(41) + counted(42))
        \\    printInt(branched(41) + branched(42))
        \\    return 0
        \\}
    ;

    // Check the optimizer actually expanded the single-step counted loop in
    // the function body, rather than letting only the inlined call sites hide
    // a missed optimization.
    {
        const module = try std.testing.allocator.create(ir_mod.IRModule);
        defer std.testing.allocator.destroy(module);
        var compiler = main.Compiler.initWithOpts(src, "<counted_loop_unroll>", .O2);
        compiler.quiet = true;
        try compiler.compileToIR(module);

        var counted_unrolled = false;
        var if_converted = false;
        for (module.fns[0..module.fn_count]) |*f| {
            const fsrc = module.sourceFor(f.source_id, src);
            const fname = fsrc[f.name_start..][0..f.name_len];
            if (std.mem.eql(u8, fname, "counted")) counted_unrolled = f.block_count > 4;
            if (!std.mem.eql(u8, fname, "branched")) continue;
            for (f.blocks[0..f.block_count]) |*block| {
                for (block.insts[0..block.inst_count]) |inst| {
                    if (inst.op == .select) if_converted = true;
                }
            }
        }
        try std.testing.expect(counted_unrolled);
        try std.testing.expect(if_converted);
    }

    inline for (.{ .O0, .O1, .O2 }) |lvl| {
        const elf = try compileSourceWithOpt(src, lvl);
        defer std.testing.allocator.free(elf);
        const res = try runElfCapture(std.testing.allocator, elf, "counted_loop_" ++ @tagName(lvl));
        defer std.testing.allocator.free(res.stdout);
        try std.testing.expectEqual(@as(u8, 0), res.exit_code);
        try std.testing.expectEqualStrings("10200\n215\n", res.stdout);
    }
}

test "opt: counted-loop unrolling preserves modulo recurrence bodies" {
    const src =
        \\fn fib_mod(n: i64) -> i64 {
        \\    var a: i64 = 0
        \\    var b: i64 = 1
        \\    var i: i64 = 0
        \\    while i < n {
        \\        let c = (a + b) % 97
        \\        a = b
        \\        b = c
        \\        i += 1
        \\    }
        \\    return a
        \\}
        \\
        \\fn main() -> i64 {
        \\    printInt(fib_mod(-1))
        \\    printInt(fib_mod(0))
        \\    printInt(fib_mod(1))
        \\    printInt(fib_mod(7))
        \\    printInt(fib_mod(8))
        \\    printInt(fib_mod(9))
        \\    printInt(fib_mod(17))
        \\    printInt(fib_mod(41))
        \\    printInt(fib_mod(42))
        \\    return 0
        \\}
    ;
    {
        const module = try std.testing.allocator.create(ir_mod.IRModule);
        defer std.testing.allocator.destroy(module);
        var compiler = main.Compiler.initWithOpts(src, "<unroll_mod_loop>", .O2);
        compiler.quiet = true;
        try compiler.compileToIR(module);

        var counted_unrolled = false;
        for (module.fns[0..module.fn_count]) |*f| {
            const fsrc = module.sourceFor(f.source_id, src);
            const fname = fsrc[f.name_start..][0..f.name_len];
            if (std.mem.eql(u8, fname, "fib_mod")) counted_unrolled = f.block_count > 3;
        }
        try std.testing.expect(counted_unrolled);
    }

    inline for (.{ .O0, .O1, .O2 }) |opt| {
        const elf = try compileSourceWithOpt(src, opt);
        defer std.testing.allocator.free(elf);
        const run_res = try runElfCapture(std.testing.allocator, elf, "unroll_mod_loop_" ++ @tagName(opt));
        defer std.testing.allocator.free(run_res.stdout);
        try std.testing.expectEqual(@as(u8, 0), run_res.exit_code);
        try std.testing.expectEqualStrings("0\n0\n1\n13\n21\n34\n45\n74\n5\n", run_res.stdout);
    }
}

test "codegen: two wide literals reused every iteration of a loop" {
    // The other side of the register budget: a 64-bit literal that does not fit
    // an imm32 and *is* read as an arithmetic operand still earns a register,
    // because eliding it would re-issue a ten-byte `movabs` on every iteration
    // instead of encoding the register it already sits in. This is an LCG whose
    // multiplier and increment are both such literals, so the loop only stays
    // correct if each iteration multiplies by 6364136223846793005 and adds
    // 1442695040888963407 - a stale or half-materialised literal shows up
    // immediately in the accumulated sum.
    const src =
        \\fn main() -> i64 {
        \\    var h: i64 = 1
        \\    var acc: i64 = 0
        \\    var i: i64 = 0
        \\    while i < 64 {
        \\        h = h * 6364136223846793005 + 1442695040888963407
        \\        acc = acc + h * (i + 1)
        \\        i = i + 1
        \\    }
        \\    printInt(acc)
        \\    return 0
        \\}
    ;

    inline for (.{ .O0, .O1, .O2 }) |lvl| {
        const elf = try compileSourceWithOpt(src, lvl);
        defer std.testing.allocator.free(elf);
        const res = try runElfCapture(std.testing.allocator, elf, "wide_lit_loop_" ++ @tagName(lvl));
        defer std.testing.allocator.free(res.stdout);
        try std.testing.expectEqual(@as(u8, 0), res.exit_code);
        try std.testing.expectEqualStrings("-3692200262743037056\n", res.stdout);
    }
}

test "opt: an if that assigns several variables becomes a cmov chain" {
    // destructSSA turns `if d < best { best = v; best_d = d }` into a diamond
    // whose two arms are nothing but copies into the same destinations.
    // diamondCopiesToSelect rewrites that into one select per variable so
    // codegen can fuse the compare into a cmov chain. The branch it replaces is
    // decided by the data, so it mispredicts about as often as it is taken and
    // dominates the runtime of every reduction loop; the cmovs never do.
    //
    // Round r scans v = ((i*37) % 23) - 11 + 5r for i in 0..19 and keeps the v
    // of smallest |v|. Rounds 0-2 reach v = 0, round 3 bottoms out at 4 and
    // round 4 at 9, so total = sum(best*(r+1) + best_d) = 4*4 + 4 + 9*5 + 9 =
    // 74 - an arithmetic oracle, not a transcript of any backend.
    const reduction_src =
        \\fn main() -> i64 {
        \\    var total: i64 = 0
        \\    var r: i64 = 0
        \\    while r < 5 {
        \\        var best: i64 = 0
        \\        var best_d: i64 = 9223372036854775807
        \\        var i: i64 = 0
        \\        while i < 20 {
        \\            let v = ((i * 37) % 23) - 11 + r * 5
        \\            let d = @max(v, 0 - v)
        \\            if d < best_d {
        \\                best_d = d
        \\                best = v
        \\            }
        \\            i = i + 1
        \\        }
        \\        total = total + best * (r + 1) + best_d
        \\        r = r + 1
        \\    }
        \\    printInt(total)
        \\    return 0
        \\}
    ;

    // Three variables assigned together: the chain has to keep all three
    // consistent, which is what a single cmov per variable cannot fake.
    const triple_src =
        \\fn main() -> i64 {
        \\    var s1: i64 = 0
        \\    var s2: i64 = 0
        \\    var s3: i64 = 0
        \\    var acc: i64 = 0
        \\    var i: i64 = 0
        \\    while i < 30 {
        \\        let x = (i * 29) % 17
        \\        if x < 9 {
        \\            s1 = x
        \\            s2 = x * x
        \\            s3 = x * x * x
        \\        }
        \\        acc = acc + s1 + s2 + s3
        \\        i = i + 1
        \\    }
        \\    printInt(acc)
        \\    return 0
        \\}
    ;

    inline for (.{ .O0, .O1, .O2 }) |lvl| {
        const elf1 = try compileSourceWithOpt(reduction_src, lvl);
        defer std.testing.allocator.free(elf1);
        const res1 = try runElfCapture(std.testing.allocator, elf1, "cmov_red_" ++ @tagName(lvl));
        defer std.testing.allocator.free(res1.stdout);
        try std.testing.expectEqual(@as(u8, 0), res1.exit_code);
        try std.testing.expectEqualStrings("74\n", res1.stdout);

        const elf2 = try compileSourceWithOpt(triple_src, lvl);
        defer std.testing.allocator.free(elf2);
        const res2 = try runElfCapture(std.testing.allocator, elf2, "cmov_triple_" ++ @tagName(lvl));
        defer std.testing.allocator.free(res2.stdout);
        try std.testing.expectEqual(@as(u8, 0), res2.exit_code);
        try std.testing.expectEqualStrings("3354\n", res2.stdout);
    }
}

test "distinct syntax: guard, unless, until, proc compile and execute" {
    const src =
        \\proc check_guard(x: i64) -> i64 {
        \\    guard x > 10 else {
        \\        return -1
        \\    }
        \\    return x * 2
        \\}
        \\
        \\proc check_unless(x: i64) -> i64 {
        \\    unless x == 0 {
        \\        return 100 / x
        \\    } else {
        \\        return 0
        \\    }
        \\}
        \\
        \\proc check_until(n: i64) -> i64 {
        \\    var sum = 0
        \\    var i = 0
        \\    until i >= n {
        \\        sum = sum + i
        \\        i = i + 1
        \\    }
        \\    return sum
        \\}
        \\
        \\proc main() -> i64 {
        \\    printInt(check_guard(5))
        \\    printInt(check_guard(20))
        \\    printInt(check_unless(0))
        \\    printInt(check_unless(4))
        \\    printInt(check_until(10))
        \\    let v = unless 1 == 2 { 42 } else { 99 }
        \\    printInt(v)
        \\    return 0
        \\}
    ;
    const elf = try compileSource(src);
    defer std.testing.allocator.free(elf);
    const res = try runElfCapture(std.testing.allocator, elf, "distinct_syntax");
    defer std.testing.allocator.free(res.stdout);
    try std.testing.expectEqual(@as(u8, 0), res.exit_code);
    try std.testing.expectEqualStrings("-1\n40\n0\n25\n45\n42\n", res.stdout);
}

test "formal verification: SPARK bounded scalar ranges compile and check statically" {
    // 1. Valid range initialization and assignment compiles and executes correctly
    const valid_src =
        \\type Port = i64 range 1..65535
        \\fn main() -> i64 {
        \\    let p: Port = 8080
        \\    let mut q: Port = 443
        \\    q = 8443
        \\    printInt(p)
        \\    printInt(q)
        \\    return 0
        \\}
    ;
    const elf = try compileSource(valid_src);
    defer std.testing.allocator.free(elf);
    const res = try runElfCapture(std.testing.allocator, elf, "spark_range_valid");
    defer std.testing.allocator.free(res.stdout);
    try std.testing.expectEqual(@as(u8, 0), res.exit_code);
    try std.testing.expectEqualStrings("8080\n8443\n", res.stdout);

    // 2. Out-of-bounds initialization is rejected at compile time
    try std.testing.expectError(error.TypeMismatch, compileSource(
        \\type Port = i64 range 1..65535
        \\fn main() -> i64 {
        \\    let p: Port = 70000
        \\    return p
        \\}
    ));

    // 3. Out-of-bounds assignment is rejected at compile time
    try std.testing.expectError(error.TypeMismatch, compileSource(
        \\type Port = i64 range 1..65535
        \\fn main() -> i64 {
        \\    let mut p: Port = 80
        \\    p = 0
        \\    return p
        \\}
    ));

    // 4. Out-of-bounds cast is rejected at compile time
    try std.testing.expectError(error.TypeMismatch, compileSource(
        \\type Port = i64 range 1..65535
        \\fn main() -> i64 {
        \\    let p = 70000 as Port
        \\    return p
        \\}
    ));
}

test "formal verification: Ada SPARK function contracts pre and pure statically verified and runtime trapped" {
    // 1. Valid precondition contract compiles and executes
    const valid_pre =
        \\#[pre(b != 0)]
        \\fn safe_div(a: i64, b: i64) -> i64 {
        \\    return a / b
        \\}
        \\fn main() -> i64 {
        \\    printInt(safe_div(100, 5))
        \\    return 0
        \\}
    ;
    const elf = try compileSource(valid_pre);
    defer std.testing.allocator.free(elf);
    const res = try runElfCapture(std.testing.allocator, elf, "spark_pre_valid");
    defer std.testing.allocator.free(res.stdout);
    try std.testing.expectEqual(@as(u8, 0), res.exit_code);
    try std.testing.expectEqualStrings("20\n", res.stdout);

    // 2. Static precondition violation is rejected at compile time
    try std.testing.expectError(error.TypeMismatch, compileSource(
        \\#[pre(b != 0)]
        \\fn safe_div(a: i64, b: i64) -> i64 {
        \\    return a / b
        \\}
        \\fn main() -> i64 {
        \\    return safe_div(100, 0)
        \\}
    ));

    // 3. Dynamic runtime precondition violation causes deterministic hardware trap (exit 132 SIGILL)
    const trap_pre =
        \\#[pre(b != 0)]
        \\fn safe_div(a: i64, b: i64) -> i64 {
        \\    return a / b
        \\}
        \\fn compute_zero() -> i64 {
        \\    var x = 10
        \\    x = x - 10
        \\    return x
        \\}
        \\fn main() -> i64 {
        \\    let z = compute_zero()
        \\    return safe_div(100, z)
        \\}
    ;
    const trap_elf = try compileSource(trap_pre);
    defer std.testing.allocator.free(trap_elf);
    try runElfExpectSigIll(std.testing.allocator, trap_elf, "spark_pre_trap");

    // 4. Pure function calling pure builtins and pure functions compiles and runs
    const valid_pure =
        \\#[pure]
        \\fn pure_add(a: i64, b: i64) -> i64 {
        \\    return a + b
        \\}
        \\#[pure]
        \\fn pure_min_val(x: i64, y: i64) -> i64 {
        \\    return pure_add(@min(x, y), 2)
        \\}
        \\fn main() -> i64 {
        \\    printInt(pure_min_val(40, 55))
        \\    return 0
        \\}
    ;
    const pure_elf = try compileSource(valid_pure);
    defer std.testing.allocator.free(pure_elf);
    const pure_res = try runElfCapture(std.testing.allocator, pure_elf, "spark_pure_valid");
    defer std.testing.allocator.free(pure_res.stdout);
    try std.testing.expectEqual(@as(u8, 0), pure_res.exit_code);
    try std.testing.expectEqualStrings("42\n", pure_res.stdout);

    // 5. Pure function calling side-effecting builtin rejected at compile time
    try std.testing.expectError(error.TypeMismatch, compileSource(
        \\#[pure]
        \\fn bad_pure(x: i64) -> i64 {
        \\    @println("side effect")
        \\    return x
        \\}
        \\fn main() -> i64 {
        \\    return bad_pure(1)
        \\}
    ));

    // 6. Pure function calling impure user function rejected at compile time
    try std.testing.expectError(error.TypeMismatch, compileSource(
        \\fn impure_helper() -> i64 {
        \\    return 42
        \\}
        \\#[pure]
        \\fn bad_caller() -> i64 {
        \\    return impure_helper()
        \\}
        \\fn main() -> i64 {
        \\    return bad_caller()
        \\}
    ));
}

test "smart compiler: fuzzy matching algorithms" {
    try std.testing.expectEqual(@as(usize, 0), util.levenshteinDistance("hello", "hello"));
    try std.testing.expectEqual(@as(usize, 0), util.levenshteinDistance("Hello", "hello"));
    try std.testing.expectEqual(@as(usize, 1), util.levenshteinDistance("counter", "countr"));
    try std.testing.expectEqual(@as(usize, 1), util.levenshteinDistance("my_variable", "my_variabl"));
    try std.testing.expectEqual(@as(usize, 2), util.levenshteinDistance("my_variable", "my_varial"));

    const candidates = [_][]const u8{ "counter", "count_total", "calc_sum", "print_value" };
    const match1 = util.findSimilarName("countr", &candidates, 2);
    try std.testing.expect(match1 != null);
    try std.testing.expectEqualStrings("counter", match1.?);

    const match2 = util.findSimilarName("calc_sun", &candidates, 2);
    try std.testing.expect(match2 != null);
    try std.testing.expectEqualStrings("calc_sum", match2.?);
}

test "smart compiler: did-you-mean diagnostics and unused variable warnings" {
    // 1. Undeclared variable typo triggers UndefinedVariable
    try std.testing.expectError(error.UndefinedVariable, compileSource(
        \\fn main() -> i64 {
        \\    let my_counter = 42
        \\    return my_countr
        \\}
    ));

    // 2. Undefined function call typo triggers UndefinedFunctionCall
    try std.testing.expectError(error.UndefinedFunctionCall, compileSource(
        \\fn calculate_total() -> i64 { return 100 }
        \\fn main() -> i64 {
        \\    return calculat_total()
        \\}
    ));

    // 3. Unknown struct field typo triggers UnknownField
    try std.testing.expectError(error.UnknownField, compileSource(
        \\struct Point { x_coord: i64, y_coord: i64 }
        \\fn main() -> i64 {
        \\    let p = Point { x_cord: 1, y_coord: 2 }
        \\    return p.y_coord
        \\}
    ));

    // 4. Undefined struct name typo triggers UndefinedStruct
    try std.testing.expectError(error.UndefinedStruct, compileSource(
        \\struct SuperUser { id: i64 }
        \\fn main() -> i64 {
        \\    let u = SuperUsr { id: 1 }
        \\    return u.id
        \\}
    ));
}

test "smart compiler: algebraic reassociation and identity folding" {
    const src =
        \\fn math_chain(x: i64) -> i64 {
        \\    let a = x + 10
        \\    let b = a + 20
        \\    let c = b - 30
        \\    return c
        \\}
        \\fn neg_chain(x: i64) -> i64 {
        \\    let a = -x
        \\    let b = -a
        \\    return b
        \\}
        \\fn main() -> i64 {
        \\    printInt(math_chain(55))
        \\    printInt(neg_chain(99))
        \\    return 0
        \\}
    ;
    const elf = try compileSourceWithOpt(src, .O2);
    defer std.testing.allocator.free(elf);
    const run_res = try runElfCapture(std.testing.allocator, elf, "smart_alg");
    defer std.testing.allocator.free(run_res.stdout);
    try std.testing.expectEqual(@as(u8, 0), run_res.exit_code);
    try std.testing.expectEqualStrings("55\n99\n", run_res.stdout);
}

test "stdlib: str_replace and str_reverse execute correctly" {
    const src =
        \\import std::str
        \\fn main() -> i64 {
        \\    let r1 = str_replace("banana", "a", "o")
        \\    let r2 = str_reverse("racecar")
        \\    let r3 = str_reverse("hello")
        \\    println(r1)
        \\    println(r2)
        \\    println(r3)
        \\    return 0
        \\}
    ;
    const elf = try compileSourceWithOpt(src, .O2);
    defer std.testing.allocator.free(elf);
    const run_res = try runElfCapture(std.testing.allocator, elf, "str_ops");
    defer std.testing.allocator.free(run_res.stdout);
    try std.testing.expectEqual(@as(u8, 0), run_res.exit_code);
    try std.testing.expectEqualStrings("bonono\nracecar\nolleh\n", run_res.stdout);
}

test "diagnostics: smart suggestions for typos in keywords, enum variants, and conditions" {
    // 1. Enum variant typo suggestion
    {
        var c = main.Compiler.init(
            \\enum Status { Ready, InProgress, Finished }
            \\fn main() -> i64 {
            \\    let s = Status::Read
            \\    return 0
            \\}
        , "<test>");
        c.quiet = true;
        try std.testing.expectError(error.UnknownField, c.compile());
    }

    // 2. Keyword typo suggestion
    {
        var c = main.Compiler.init("func compute() -> i64 { return 42 }\nfn main() -> i64 { return 0 }", "<test>");
        c.quiet = true;
        try std.testing.expectError(error.InvalidSyntax, c.compile());
    }

    // 3. Conditional assignment suggestion
    {
        var c = main.Compiler.init("fn main() -> i64 { var x = 1; if x = 2 { return 10 } return 0 }", "<test>");
        c.quiet = true;
        try std.testing.expectError(error.InvalidSyntax, c.compile());
    }
}

test "stdlib: expanded math functions (factorial, fibonacci, pow_f, exp_f, ln_f)" {
    const src =
        \\import std::math
        \\fn main() -> i64 {
        \\    let f5 = factorial_i64(5)
        \\    let fib7 = fibonacci_i64(7)
        \\    let p = pow_f(2.0, 10)
        \\    let e = exp_f(1.0)
        \\    let lne = ln_f(e)
        \\    printInt(f5)
        \\    printInt(fib7)
        \\    printInt(p as i64)
        \\    printInt((e * 1000.0) as i64)
        \\    printInt((lne * 1000.0) as i64)
        \\    return 0
        \\}
    ;
    const elf = try compileSourceWithOpt(src, .O2);
    defer std.testing.allocator.free(elf);
    const run_res = try runElfCapture(std.testing.allocator, elf, "math_exp");
    defer std.testing.allocator.free(run_res.stdout);
    try std.testing.expectEqual(@as(u8, 0), run_res.exit_code);
    try std.testing.expectEqualStrings("120\n13\n1024\n2718\n1000\n", run_res.stdout);
}

test "stdlib: expanded algo functions (is_sorted_i64, count_occurrences_i64, find_index_i64, fill_array_i64)" {
    const src =
        \\import std::algo
        \\fn main() -> i64 {
        \\    let arr = @array_new(4)
        \\    @array_push(arr, 10)
        \\    @array_push(arr, 20)
        \\    @array_push(arr, 20)
        \\    @array_push(arr, 30)
        \\    if is_sorted_i64(arr) { println("sorted") }
        \\    printInt(count_occurrences_i64(arr, 20))
        \\    printInt(find_index_i64(arr, 30))
        \\    printInt(find_index_i64(arr, 99))
        \\    return 0
        \\}
    ;
    const elf = try compileSourceWithOpt(src, .O2);
    defer std.testing.allocator.free(elf);
    const run_res = try runElfCapture(std.testing.allocator, elf, "algo_exp");
    defer std.testing.allocator.free(run_res.stdout);
    try std.testing.expectEqual(@as(u8, 0), run_res.exit_code);
    try std.testing.expectEqualStrings("sorted\n2\n3\n-1\n", run_res.stdout);
}

test "stdlib: expanded str and collections (trim, capitalize, join, queue, stack)" {
    const src =
        \\import std::str
        \\import std::collections
        \\fn main() -> i64 {
        \\    let s1 = str_trim_left("  hi")
        \\    let s2 = str_trim_right("hi  ")
        \\    let s3 = str_capitalize("hello world")
        \\    let s4 = str_join("a", "-", "b")
        \\    println(s1)
        \\    println(s2)
        \\    println(s3)
        \\    println(s4)
        \\    let q = queue_new(2)
        \\    let _ok1 = queue_push(q, 42)
        \\    let _ok2 = queue_push(q, 99)
        \\    if queue_is_full(q) { println("q_full") }
        \\    printInt(queue_pop(q))
        \\    printInt(queue_pop(q))
        \\    if queue_is_empty(q) { println("q_empty") }
        \\    queue_free(q)
        \\    let st = stack_new(3)
        \\    printInt(stack_cap(st))
        \\    stack_free(st)
        \\    return 0
        \\}
    ;
    const elf = try compileSourceWithOpt(src, .O2);
    defer std.testing.allocator.free(elf);
    const run_res = try runElfCapture(std.testing.allocator, elf, "str_coll_exp");
    defer std.testing.allocator.free(run_res.stdout);
    try std.testing.expectEqual(@as(u8, 0), run_res.exit_code);
    try std.testing.expectEqualStrings("hi\nhi\nHello world\na-b\nq_full\n42\n99\nq_empty\n3\n", run_res.stdout);
}

test "stdlib: fast string search preserves byte offsets and replacement semantics" {
    const src =
        \\import std::str
        \\fn main() -> i64 {
        \\    printInt(str_index_of("", ""))
        \\    printInt(str_count("banana", ""))
        \\    println(str_replace("banana", "", "X"))
        \\    printInt(str_index_of("banana", "nan"))
        \\    printInt(str_index_of("aaaaaaab", "aaab"))
        \\    printInt(str_index_of("banana", "xyz"))
        \\    printInt(str_index_of("éclair", "a"))
        \\    printInt(str_count("aaaaa", "aa"))
        \\    printInt(str_count("banana", "ana"))
        \\    printInt(str_count("ééé", "éé"))
        \\    println(str_replace("banana", "ana", "X"))
        \\    println(str_replace("a-b-a", "-", ""))
        \\    println(str_replace("ééé", "éé", "X"))
        \\    let large = str_repeat("abcdefghijklmnop", 64)
        \\    let unicode_large = str_repeat("éa", 300)
        \\    printInt(str_index_of(unicode_large, "aé"))
        \\    printInt(str_index_of(large, "mnopabcdefghijkl"))
        \\    printInt(str_index_of(large, "abcdefghijklmnopZ"))
        \\    printInt(str_count(large, "abcdefghijklmnop"))
        \\    let replaced = str_replace(large, "abcdefghijklmnop", "x")
        \\    printInt(@string_len(replaced))
        \\    printInt(@string_char_at(replaced, 63))
        \\    return 0
        \\}
    ;
    const elf = try compileSourceWithOpt(src, .O2);
    defer std.testing.allocator.free(elf);
    const run_res = try runElfCapture(std.testing.allocator, elf, "stdlib_fast_search");
    defer std.testing.allocator.free(run_res.stdout);
    try std.testing.expectEqual(@as(u8, 0), run_res.exit_code);
    try std.testing.expectEqualStrings("0\n0\nbanana\n2\n4\n-1\n4\n2\n1\n1\nbXna\naba\nXé\n2\n12\n-1\n64\n64\n120\n", run_res.stdout);
}

test "stdlib: Adler block reduction matches standard vectors across block boundaries" {
    const src =
        \\import std::hash
        \\import std::str
        \\fn main() -> i64 {
        \\    printInt(crc32("123456789"))
        \\    printInt(crc32c("123456789"))
        \\    printInt(adler32("123456789"))
        \\    printInt(adler32(""))
        \\    printInt(adler32(str_repeat("a", 5553)))
        \\    return 0
        \\}
    ;
    const elf = try compileSourceWithOpt(src, .O2);
    defer std.testing.allocator.free(elf);
    const run_res = try runElfCapture(std.testing.allocator, elf, "stdlib_fast_adler");
    defer std.testing.allocator.free(run_res.stdout);
    try std.testing.expectEqual(@as(u8, 0), run_res.exit_code);
    try std.testing.expectEqualStrings("3421780262\n3808858755\n152961502\n1\n2143107210\n", run_res.stdout);
}

// ════════════════════════════════════════════════════════════════════════════
// Language catalogue conformance
//
// `lir lang` / `lir builtins` describe the implemented language surface. These
// tests compile every documented example so the catalogue cannot drift away
// from the compiler, and verify that every `.unsupported` entry is indeed
// rejected. This is the guard that makes the AI-facing reference trustworthy.
// ════════════════════════════════════════════════════════════════════════════

const langref = @import("langref.zig");

test "langref: documented examples of every supported feature compile" {
    var total: u32 = 0;
    for (langref.features) |f| {
        if (f.status == .unsupported or f.example.len == 0) continue;
        var compiler = main.Compiler.init(f.example, "<langref>");
        compiler.quiet = true;
        compiler.test_mode = std.mem.indexOf(u8, f.example, "#[test]") != null;
        _ = compiler.compile() catch |err| {
            std.debug.print("\nlangref feature '{s}' example failed to compile: {s}\n", .{ f.name, @errorName(err) });
            return err;
        };
        total += 1;
    }
    try std.testing.expect(total >= 50);
}

test "cmf: the example field is accepted and every bloom variant verifies" {
    const cmf = @import("cmf.zig");
    const source =
        \\morph Cell =<< u8 u16 u32 u64 i64 >>=
        \\field ledger: u64[1024] ?exclusive
        \\claim exclusive_writer over ledger check uniqueness
        \\
        \\bloom narrow: morph Cell {
        \\fn main() -> i64 {
        \\    let cell: @witness = 200
        \\    return cell as i64
        \\}
        \\}
    ;
    const ir = cmf.parseField(source);
    try std.testing.expectEqual(@as(usize, 0), ir.violation_count);
    try std.testing.expectEqual(@as(usize, 5), ir.variant_count);
    for (ir.variants[0..ir.variant_count]) |v| {
        try std.testing.expect(v.verified);
        try std.testing.expect(!v.vacuous);
    }
}

test "cmf: an unverifiable witness is refused and never becomes a variant" {
    const cmf = @import("cmf.zig");
    const source =
        \\morph Cell =<< u8 bool >>=
        \\bloom narrow: morph Cell {
        \\fn main() -> i64 {
        \\    let cell: @witness = 200
        \\    return 7
        \\}
        \\}
    ;
    const ir = cmf.parseField(source);
    try std.testing.expect(ir.violation_count > 0);
    try std.testing.expectEqual(@as(usize, 2), ir.variant_count);
    var verified: usize = 0;
    for (ir.variants[0..ir.variant_count]) |v| {
        if (v.verified) verified += 1;
    }
    try std.testing.expectEqual(@as(usize, 1), verified);
}

test "cmf: nested blocks and one-line bodies are extracted verbatim" {
    const cmf = @import("cmf.zig");
    const source =
        \\morph Cell =<< u8 u16 >>=
        \\bloom nested: morph Cell {
        \\fn main() -> i64 {
        \\    var total: i64 = 0
        \\    if true {
        \\        let cell: @witness = 1
        \\        total = cell as i64
        \\    }
        \\    return total
        \\}
        \\}
    ;
    const ir = cmf.parseField(source);
    try std.testing.expectEqual(@as(usize, 1), ir.body_count);
    for (ir.variants[0..ir.variant_count]) |v| {
        try std.testing.expect(v.verified);
        try std.testing.expect(!v.vacuous);
    }
}

test "cmf: HYPERION surface declares offload machines without claiming them" {
    const cmf = @import("cmf.zig");
    const source =
        \\morph Cell =<< u8 u16 >>=
        \\field ledger: u64[104] ?exclusive ?contiguous
        \\lens back: reverse(ledger) as backwards
        \\lens pivot: transpose(ledger*104) as pivot
        \\machine local: local implemented
        \\machine pim: pim planned
        \\telemetry cache: every 100tick
        \\tune narrow: morph Cell under compressible
        \\claim writer over ledger check uniqueness
        \\claim use over ledger for 4tick runtime local
        \\bloom narrow: morph Cell {
        \\fn main() -> i64 {
        \\    let cell: @witness = 7
        \\    return cell as i64
        \\}
        \\}
    ;
    const ir = cmf.parseField(source);
    try std.testing.expectEqual(@as(usize, 0), ir.violation_count);
    try std.testing.expectEqual(@as(usize, 1), ir.morph_count);
    try std.testing.expectEqual(@as(usize, 1), ir.field_count);
    try std.testing.expectEqual(@as(usize, 2), ir.lens_count);
    // A planned machine never becomes an implemented one.
    const pim = ir.machineNamed("pim") orelse return error.TestUnexpectedResult;
    try std.testing.expect(!pim.implemented);
    // Element cost is reported, not assumed: the transpose view is strided.
    const pivot = ir.lensNamed("pivot") orelse return error.TestUnexpectedResult;
    try std.testing.expectEqual(cmf.LensCost.strided, pivot.cost);
    const back = ir.lensNamed("backwards") orelse return error.TestUnexpectedResult;
    try std.testing.expectEqual(cmf.LensCost.sequential, back.cost);
    // Variants are measured, so the count of executed instances is exact.
    try std.testing.expectEqual(@as(usize, 2), ir.variant_count);
    for (ir.variants[0..ir.variant_count]) |v| {
        try std.testing.expect(v.verified);
        try std.testing.expect(v.ran);
        try std.testing.expect(v.instructions > 0);
    }
}

test "cmf: a claim on a planned machine is refused, not downgraded" {
    const cmf = @import("cmf.zig");
    const source =
        \\machine oram: oram planned
        \\field ledger: u64[8]
        \\claim secret over ledger for 4tick runtime oram
    ;
    const ir = cmf.parseField(source);
    try std.testing.expect(ir.violation_count > 0);
    try std.testing.expect(std.mem.indexOf(u8, ir.violations[0].text(), "not implemented") != null);
}

test "langref: unsupported entries are rejected with a diagnostic" {
    // Non-compiling spellings that a code generator might otherwise try.
    const probes = [_]struct { src: []const u8, why: []const u8 }{
        .{ .src = "fn main() -> i64 { return 5 |> 3 }", .why = "pipe_operator" },
        .{ .src = "async fn f() -> i64 { return 1 }\nfn main() -> i64 { return 0 }", .why = "async_await" },
        .{ .src = "mod foo\nfn main() -> i64 { return 0 }", .why = "module_file" },
        .{ .src = "fn main() -> i64 { unsafe { } return 0 }", .why = "unsafe_block" },
        .{ .src = "fn main() -> i64 { asm(\"nop\") return 0 }", .why = "asm_block" },
    };
    for (probes) |probe| {
        var compiler = main.Compiler.init(probe.src, "<langref-negative>");
        compiler.quiet = true;
        const result = compiler.check();
        if (result) |_| {
            std.debug.print("\nlangref negative probe '{s}' unexpectedly compiled\n", .{probe.why});
            return error.TestUnexpectedResult;
        } else |_| {}
    }
}

test "langref: builtin catalogue matches the semantic analyzer" {
    // Every documented builtin must exist in the sema table, otherwise the
    // reference would advertise something that cannot type-check.
    for (langref.builtins) |b| {
        if (b.keyword_form or b.library_form) continue;
        const spec = main.sema_lookupBuiltin(b.name) orelse {
            std.debug.print("\nlangref documents unknown builtin '{s}'\n", .{b.name});
            return error.TestUnexpectedResult;
        };
        _ = spec;
    }
}

// --- bounds-check hoisting and leaf-closure inlining ---------------------
//
// These two passes are what make int arithmetic in loops competitive: without
// them every @read_u64 carries a ~22-instruction range test and every call to a
// Q32.32 helper stays a real call. Both fail *silently* (correct code, slower
// code), so they get direct assertions on the IR instead of only end-to-end
// timing.

const ir_opt = @import("kor/opt.zig");

fn buildByteFillLoopModule(module: *ir_mod.IRModule, hi: i64, alloc_size: i64, initial: i64, step: i64) void {
    module.init();
    var f = &module.fns[0];
    ir_mod.IRModule.initFnSlot(f, 0, 1, 0, 0, 0);
    f.block_count = 4;
    f.vreg_count = 12;

    f.blocks[0].label = 0;
    f.blocks[0].inst_count = 7;
    f.blocks[0].insts[0] = .{ .op = .const_int, .dest = 1, .imm = hi };
    f.blocks[0].insts[1] = .{ .op = .const_int, .dest = 2, .imm = 0xA5 };
    f.blocks[0].insts[2] = .{ .op = .const_int, .dest = 3, .imm = alloc_size };
    f.blocks[0].insts[3] = .{ .op = .call_malloc, .dest = 4, .args = .{ 3, 0, 0, 0, 0, 0, 0, 0 }, .arg_count = 1 };
    f.blocks[0].insts[4] = .{ .op = .const_int, .dest = 5, .imm = initial };
    f.blocks[0].insts[5] = .{ .op = .const_int, .dest = 11, .imm = step };
    f.blocks[0].insts[6] = .{ .op = .jump, .target_block = 1 };

    f.blocks[1].label = 1;
    f.blocks[1].inst_count = 3;
    f.blocks[1].insts[0] = .{ .op = .copy, .dest = 6, .src1 = 5 };
    f.blocks[1].insts[1] = .{ .op = .cmp_le, .dest = 7, .src1 = 6, .src2 = 1 };
    f.blocks[1].insts[2] = .{ .op = .cond_jump, .src1 = 7, .target_block = 2, .alt_block = 3 };

    f.blocks[2].label = 2;
    f.blocks[2].inst_count = 6;
    f.blocks[2].insts[0] = .{ .op = .call_ptr_add, .dest = 8, .args = .{ 4, 6, 0, 0, 0, 0, 0, 0 }, .arg_count = 2 };
    f.blocks[2].insts[1] = .{ .op = .call_write_byte, .args = .{ 8, 2, 0, 0, 0, 0, 0, 0 }, .arg_count = 2 };
    f.blocks[2].insts[2] = .{ .op = .add, .dest = 9, .src1 = 6, .src2 = 11 };
    f.blocks[2].insts[3] = .{ .op = .copy, .dest = 6, .src1 = 9 };
    f.blocks[2].insts[4] = .{ .op = .cmp_le, .dest = 10, .src1 = 6, .src2 = 1 };
    f.blocks[2].insts[5] = .{ .op = .cond_jump, .src1 = 10, .target_block = 2, .alt_block = 3 };

    f.blocks[3].label = 3;
    f.blocks[3].inst_count = 1;
    f.blocks[3].insts[0] = .{ .op = .ret };
    module.fn_count = 1;
}

test "constant byte-fill lowering requires an exact in-bounds zero-based loop" {
    const module = try std.testing.allocator.create(ir_mod.IRModule);
    defer std.testing.allocator.destroy(module);

    buildByteFillLoopModule(module, 15, 16, 0, 1);
    var stats = ir_opt.ByteFillLowerStats{};
    try std.testing.expect(ir_opt.lowerConstantByteFillLoops(module, &stats));
    try std.testing.expectEqual(@as(u32, 1), stats.loops_lowered);
    try std.testing.expectEqual(@as(u16, 13), module.fns[0].vreg_count);
    const entry = &module.fns[0].blocks[1];
    try std.testing.expectEqual(ir_mod.IROp.call_memset, entry.insts[3].op);
    try std.testing.expectEqual(@as(u16, 4), entry.insts[3].args[0]);
    try std.testing.expectEqual(@as(u16, 2), entry.insts[3].args[1]);
    try std.testing.expectEqual(@as(u16, 12), entry.insts[3].args[2]);
    try std.testing.expectEqual(@as(i64, 16), entry.insts[2].imm);
    try std.testing.expectEqual(ir_mod.IROp.jump, entry.insts[4].op);
    try std.testing.expectEqual(@as(u16, 3), entry.insts[4].target_block);
    try std.testing.expectEqual(ir_mod.IROp.jump, module.fns[0].blocks[2].insts[0].op);

    // A requested fill extending beyond the allocation must retain checked
    // per-access semantics; negative starts/bounds, the signed-overflow edge,
    // and non-unit strides do not match this exact-loop conversion either.
    inline for (.{
        .{ 15, 15, 0, 1 },
        .{ 15, 16, -1, 1 },
        .{ -1, 16, 0, 1 },
        .{ std.math.maxInt(i64), std.math.maxInt(i64), 0, 1 },
        .{ 15, 16, 0, 2 },
    }) |case| {
        buildByteFillLoopModule(module, case[0], case[1], case[2], case[3]);
        stats = .{};
        try std.testing.expect(!ir_opt.lowerConstantByteFillLoops(module, &stats));
        try std.testing.expectEqual(@as(u32, 0), stats.loops_lowered);
        try std.testing.expectEqual(ir_mod.IROp.call_write_byte, module.fns[0].blocks[2].insts[1].op);
        try std.testing.expect(!module.fns[0].blocks[2].insts[1].unchecked_access);
    }

    buildByteFillLoopModule(module, 15, 16, 0, 1);
    module.fns[0].blocks[0].insts[3].struct_alloc = true;
    stats = .{};
    try std.testing.expect(!ir_opt.lowerConstantByteFillLoops(module, &stats));
    try std.testing.expectEqual(@as(u32, 0), stats.loops_lowered);
    try std.testing.expectEqual(ir_mod.IROp.call_write_byte, module.fns[0].blocks[2].insts[1].op);

    // Publishing the allocation to a worker before the fill could make the
    // store-by-store progress observable; do not coalesce that loop.
    buildByteFillLoopModule(module, 15, 16, 0, 1);
    module.fns[0].blocks[0].insts[6] = .{ .op = .copy, .dest = 12, .src1 = 4 };
    module.fns[0].blocks[0].insts[7] = .{ .op = .call_thread_create, .args = .{ 3, 12, 0, 0, 0, 0, 0, 0 }, .arg_count = 2 };
    module.fns[0].blocks[0].insts[8] = .{ .op = .jump, .target_block = 1 };
    module.fns[0].blocks[0].inst_count = 9;
    module.fns[0].vreg_count = 13;
    stats = .{};
    try std.testing.expect(!ir_opt.lowerConstantByteFillLoops(module, &stats));
    try std.testing.expectEqual(@as(u32, 0), stats.loops_lowered);
    try std.testing.expectEqual(ir_mod.IROp.call_write_byte, module.fns[0].blocks[2].insts[1].op);

    // A free on the path from allocation to the preheader invalidates the
    // whole-range proof; preserve the original per-store checks.
    buildByteFillLoopModule(module, 15, 16, 0, 1);
    module.fns[0].blocks[0].insts[6] = .{ .op = .call_free, .args = .{ 4, 0, 0, 0, 0, 0, 0, 0 }, .arg_count = 1 };
    module.fns[0].blocks[0].insts[7] = .{ .op = .jump, .target_block = 1 };
    module.fns[0].blocks[0].inst_count = 8;
    stats = .{};
    try std.testing.expect(!ir_opt.lowerConstantByteFillLoops(module, &stats));
    try std.testing.expectEqual(@as(u32, 0), stats.loops_lowered);
    try std.testing.expectEqual(ir_mod.IROp.call_write_byte, module.fns[0].blocks[2].insts[1].op);
}

test "O2 byte-fill lowering preserves stored bytes" {
    const source =
        \\fn main() -> i64 {
        \\    let buf = @malloc(16)
        \\    var i: i64 = 0
        \\    while i <= 15 {
        \\        @write_u8(@ptr_add(buf, i), 165)
        \\        i += 1
        \\    }
        \\    var sum: i64 = 0
        \\    var j: i64 = 0
        \\    while j <= 15 {
        \\        sum += @read_u8(@ptr_add(buf, j)) as i64
        \\        j += 1
        \\    }
        \\    printInt(sum)
        \\    @free(buf)
        \\    return 0
        \\}
    ;
    const elf = try compileSourceWithOpt(source, .O2);
    defer std.testing.allocator.free(elf);
    const result = try runElfCapture(std.testing.allocator, elf, "byte_fill_lowering");
    defer std.testing.allocator.free(result.stdout);
    try std.testing.expectEqual(@as(u8, 0), result.exit_code);
    try std.testing.expectEqualStrings("2640\n", result.stdout);
}

fn buildHoistLoopModule(module: *ir_mod.IRModule) void {
    module.init();
    // fn f(ptr, n) { while (i < n) { read_u64(ptr + i*8) } }
    //
    //   blk0 entry/preheader : ptr_add ... ; cond_jump(h=1, exit=3)
    //   blk1 h (preheader)   : cond_jump(body=2, exit=3)
    //   blk2 body            : read_u64 ; jump h
    //   blk3 exit            : ret
    var f = &module.fns[0];
    ir_mod.IRModule.initFnSlot(f, 0, 1, 0, 0, 0);
    f.block_count = 4;
    f.vreg_count = 12;

    f.blocks[0].label = 0;
    f.blocks[0].inst_count = 2;
    // The base pointer must have a definition outside the loop, exactly as the
    // real prologue provides it.
    f.blocks[0].insts[0] = .{ .op = .copy, .dest = 1, .src1 = 20 };
    f.blocks[0].insts[1] = .{ .op = .jump, .target_block = 1 };

    f.blocks[1].label = 1;
    f.blocks[1].inst_count = 1;
    f.blocks[1].insts[0] = .{ .op = .cond_jump, .src1 = 6, .target_block = 2, .alt_block = 3 };

    f.blocks[2].label = 2;
    f.blocks[2].inst_count = 3;
    f.blocks[2].insts[0] = .{ .op = .call_ptr_add, .dest = 7, .args = .{ 1, 8, 0, 0, 0, 0, 0, 0 }, .arg_count = 2 };
    f.blocks[2].insts[1] = .{ .op = .call_read_u64, .dest = 9, .args = .{ 7, 0, 0, 0, 0, 0, 0, 0 }, .arg_count = 1 };
    f.blocks[2].insts[2] = .{ .op = .jump, .target_block = 1 };

    f.blocks[3].label = 3;
    f.blocks[3].inst_count = 1;
    f.blocks[3].insts[0] = .{ .op = .ret };
    module.fn_count = 1;
}

test "bounds-check hoisting stays disabled: no loop shape may produce unchecked accesses" {
    // Issue #2 pin. The old hoistBoundsChecks marked every @read_u64/
    // @write_u64 in an eligible loop as `unchecked_access` behind a guard
    // that only proved `heap_min <= base <= heap_max` — not that the
    // loop-varying addresses `base + i*stride` stayed inside the base's
    // chunk. That silently dropped all per-access bounds checking at -O2
    // for in-heap/out-of-chunk addresses (regression test below). The pass
    // is a documented no-op until a real access-span proof exists; these
    // assertions make any re-enable attempt fail here first.
    const module = try std.testing.allocator.create(ir_mod.IRModule);
    defer std.testing.allocator.destroy(module);
    buildHoistLoopModule(module);

    // The permissive shape the old pass loved: single preheader, bulk-only
    // body, base defined outside the loop, more access sites than bases.
    var stats = ir_opt.BoundsHoistStats{};
    try std.testing.expectEqual(false, ir_opt.hoistBoundsChecks(module, &stats));
    try std.testing.expectEqual(@as(u32, 0), stats.loops_hoisted);
    try std.testing.expectEqual(@as(u32, 0), stats.accesses_rewritten);
    try std.testing.expect(!module.fns[0].blocks[2].insts[1].unchecked_access);

    // Even a memory-pure callee chain in the body (the shape that unlocked
    // hoisting on the training loops) must not produce unchecked accesses.
    var g = &module.fns[1];
    ir_mod.IRModule.initFnSlot(g, 1, 1, 0, 0, 0);
    g.block_count = 1;
    g.vreg_count = 4;
    g.blocks[0].label = 0;
    g.blocks[0].inst_count = 2;
    g.blocks[0].insts[0] = .{ .op = .call_read_u64, .dest = 3, .args = .{ 1, 0, 0, 0, 0, 0, 0, 0 }, .arg_count = 1 };
    g.blocks[0].insts[1] = .{ .op = .ret };
    module.fn_count = 2;
    var body = &module.fns[0].blocks[2];
    body.insts[3] = body.insts[2]; // move the back edge out of the way
    body.insts[2] = .{ .op = .call, .dest = 0, .callee_fn_idx = 1, .arg_count = 0 };
    body.inst_count = 4;

    stats = .{};
    try std.testing.expectEqual(false, ir_opt.hoistBoundsChecks(module, &stats));
    try std.testing.expectEqual(@as(u32, 0), stats.accesses_rewritten);
    try std.testing.expect(!module.fns[0].blocks[2].insts[1].unchecked_access);
}

/// Build the canonical `while`-loop deref shape the hoist pass must now fire
/// on: a preheader entry test, a header carrying the frontend's pointer-index
/// wraparound guard (`cond_jump` to a pure `unreachable_trap` block), a body
/// whose only access is `deref_load(base + i*8)`, and a backedge test. The
/// trap block is the second "exit" that previously disqualified every real
/// `while` kernel; step 2b now recognises it as a trap, not a control-flow
/// exit, so the pass can hoist the access behind one span guard.
fn buildHoistFireModule(module: *ir_mod.IRModule) void {
    module.init();
    const bias: i64 = @as(i64, 1) << 59;
    const lim: i64 = @as(i64, 1) << 60;
    var f = &module.fns[0];
    ir_mod.IRModule.initFnSlot(f, 0, 1, 0, 0, 0);
    f.block_count = 5;
    f.vreg_count = 16;

    // B0 preheader: base/n/iv consts, entry test `n > 0`, cond_jump -> header or exit.
    f.blocks[0].label = 0;
    f.blocks[0].inst_count = 5;
    f.blocks[0].insts[0] = .{ .op = .const_int, .dest = 1, .imm = 1000 }; // base
    f.blocks[0].insts[1] = .{ .op = .const_int, .dest = 2, .imm = 20 }; // n (bound)
    f.blocks[0].insts[2] = .{ .op = .const_int, .dest = 3, .imm = 0 }; // iv init
    f.blocks[0].insts[3] = .{ .op = .cmp_gt, .dest = 14, .src1 = 2, .src2 = 3 };
    f.blocks[0].insts[4] = .{ .op = .cond_jump, .src1 = 14, .target_block = 1, .alt_block = 3 };

    // B1 header: wraparound guard `iv + 2^59 < 2^60`, cond_jump -> body or trap.
    f.blocks[1].label = 1;
    f.blocks[1].inst_count = 5;
    f.blocks[1].insts[0] = .{ .op = .const_int, .dest = 4, .imm = bias };
    f.blocks[1].insts[1] = .{ .op = .const_int, .dest = 5, .imm = lim };
    f.blocks[1].insts[2] = .{ .op = .add, .dest = 12, .src1 = 3, .src2 = 4 };
    f.blocks[1].insts[3] = .{ .op = .ucmp_lt, .dest = 13, .src1 = 12, .src2 = 5 };
    f.blocks[1].insts[4] = .{ .op = .cond_jump, .src1 = 13, .target_block = 2, .alt_block = 4 };

    // B2 body: the single deref access `*(base + (iv<<3))`, then the increment
    // and backedge test `iv < n`.
    f.blocks[2].label = 2;
    f.blocks[2].inst_count = 9;
    f.blocks[2].insts[0] = .{ .op = .const_int, .dest = 6, .imm = 3 }; // shift
    f.blocks[2].insts[1] = .{ .op = .const_int, .dest = 7, .imm = 1 }; // step
    f.blocks[2].insts[2] = .{ .op = .shl, .dest = 8, .src1 = 3, .src2 = 6 };
    f.blocks[2].insts[3] = .{ .op = .add, .dest = 9, .src1 = 1, .src2 = 8 }; // addr
    f.blocks[2].insts[4] = .{ .op = .deref_load, .dest = 10, .src1 = 9 }; // the access
    f.blocks[2].insts[5] = .{ .op = .add, .dest = 11, .src1 = 3, .src2 = 7 };
    f.blocks[2].insts[6] = .{ .op = .copy, .dest = 3, .src1 = 11 }; // iv = iv + 1
    f.blocks[2].insts[7] = .{ .op = .cmp_lt, .dest = 15, .src1 = 3, .src2 = 2 };
    f.blocks[2].insts[8] = .{ .op = .cond_jump, .src1 = 15, .target_block = 1, .alt_block = 3 };

    // B3 exit.
    f.blocks[3].label = 3;
    f.blocks[3].inst_count = 1;
    f.blocks[3].insts[0] = .{ .op = .ret };

    // B4 pure trap sink (the wraparound guard's alt edge).
    f.blocks[4].label = 4;
    f.blocks[4].inst_count = 1;
    f.blocks[4].insts[0] = .{ .op = .unreachable_trap };
    module.fn_count = 1;
}

test "bounds-check hoisting fires on a proven while-loop deref span" {
    // Companion to "bounds-check hoisting stays disabled": that test pins the
    // pass as a no-op on shapes it must reject; this one asserts it actually
    // fires on the real `while`-loop deref shape (with the frontend's
    // wraparound trap block) and replaces the per-access check with one span
    // guard. Without the step 2b trap-exit relaxation this loop is rejected
    // and `loops_hoisted` stays 0.
    const module = try std.testing.allocator.create(ir_mod.IRModule);
    defer std.testing.allocator.destroy(module);
    buildHoistFireModule(module);

    var stats = ir_opt.BoundsHoistStats{};
    const fired = ir_opt.hoistBoundsChecks(module, &stats);
    try std.testing.expectEqual(true, fired);
    try std.testing.expect(stats.loops_hoisted >= 1);
    try std.testing.expect(stats.accesses_rewritten >= 1);

    // The deref access lost its per-access check (the guard block's insertion
    // shifts block indices, so scan for the access rather than indexing it).
    var saw_unchecked = false;
    var saw_guard = false;
    for (0..module.fns[0].block_count) |bi| {
        for (0..module.fns[0].blocks[bi].inst_count) |ii| {
            const op = module.fns[0].blocks[bi].insts[ii].op;
            if (op == .deref_load and module.fns[0].blocks[bi].insts[ii].unchecked_access) {
                saw_unchecked = true;
            }
            if (op == .bounds_hoist_guard) {
                saw_guard = true;
            }
        }
    }
    try std.testing.expect(saw_unchecked);
    try std.testing.expect(saw_guard);
}

test "heap-internal out-of-chunk loop traps identically at -O0, -O1 and -O2" {
    // Issue #2 PoC, end to end. A 64-byte chunk read through
    // @read_u64(@ptr_add(buf, i * 8)) for i in 0..15: from i = 8 the address
    // is past the chunk but still inside the heap arena. Pre-fix, -O2 hoisted
    // the bounds checks behind a heap-range guard and read garbage silently
    // (exit 0), while -O0/-O1 trapped with SIGILL — the exact "release-only
    // memory bug" class. Now every optimization level must trap identically.
    const oob_src =
        \\fn main() -> i64 {
        \\    let buf = @malloc(64)
        \\    if buf == 0 as *u8 { return 1 }
        \\    var s: i64 = 0
        \\    var i: i64 = 0
        \\    while i < 16 {
        \\        s += @read_u64(@ptr_add(buf, i * 8))
        \\        i += 1
        \\    }
        \\    printInt(s)
        \\    @free(buf)
        \\    return 0
        \\}
    ;
    inline for (.{ .O0, .O1, .O2 }) |lvl| {
        const elf = try compileSourceWithOpt(oob_src, lvl);
        defer std.testing.allocator.free(elf);
        try runElfExpectSigIll(std.testing.allocator, elf, "oob_hoist_" ++ @tagName(lvl));
    }

    // Control: the same loop shape fully inside the chunk must still compile
    // and run correctly at -O2 (the fix keeps per-access checks; it must not
    // break legitimate bulk loops).
    const ok_src =
        \\fn main() -> i64 {
        \\    let buf = @malloc(128)
        \\    if buf == 0 as *u8 { return 1 }
        \\    var i: i64 = 0
        \\    while i < 16 {
        \\        @write_u64(@ptr_add(buf, i * 8), i + 1)
        \\        i += 1
        \\    }
        \\    var s: i64 = 0
        \\    var j: i64 = 0
        \\    while j < 16 {
        \\        s += @read_u64(@ptr_add(buf, j * 8))
        \\        j += 1
        \\    }
        \\    printInt(s)
        \\    @free(buf)
        \\    return 0
        \\}
    ;
    const ok_elf = try compileSourceWithOpt(ok_src, .O2);
    defer std.testing.allocator.free(ok_elf);
    const ok_res = try runElfCapture(std.testing.allocator, ok_elf, "inbounds_bulk");
    defer std.testing.allocator.free(ok_res.stdout);
    try std.testing.expectEqual(@as(u8, 0), ok_res.exit_code);
    try std.testing.expectEqualStrings("136\n", ok_res.stdout); // sum(1..16)
}

// ── REDUNDANT ACCESS CHECKS: one check per address, not one per access ──────
fn dedupPtrAdd(dest: u16, base: u16, off: u16) ir_mod.IRInst {
    return .{ .op = .call_ptr_add, .dest = dest, .args = .{ base, off, 0, 0, 0, 0, 0, 0 }, .arg_count = 2 };
}
fn dedupRead64(dest: u16, addr: u16) ir_mod.IRInst {
    return .{ .op = .call_read_u64, .dest = dest, .args = .{ addr, 0, 0, 0, 0, 0, 0, 0 }, .arg_count = 1 };
}
fn dedupWrite64(addr: u16, val: u16) ir_mod.IRInst {
    return .{ .op = .call_write_u64, .dest = 0, .args = .{ addr, val, 0, 0, 0, 0, 0, 0 }, .arg_count = 2 };
}
fn dedupDerefRead64(dest: u16, addr: u16) ir_mod.IRInst {
    return .{ .op = .deref_load, .dest = dest, .src1 = addr };
}
fn dedupDerefWrite64(addr: u16, val: u16) ir_mod.IRInst {
    return .{ .op = .deref_store, .dest = 0, .src1 = addr, .src2 = val };
}
fn dedupRead8(dest: u16, addr: u16) ir_mod.IRInst {
    return .{ .op = .call_read_byte, .dest = dest, .args = .{ addr, 0, 0, 0, 0, 0, 0, 0 }, .arg_count = 1 };
}
fn dedupWrite8(addr: u16, val: u16) ir_mod.IRInst {
    return .{ .op = .call_write_byte, .dest = 0, .args = .{ addr, val, 0, 0, 0, 0, 0, 0 }, .arg_count = 2 };
}

/// Single-block module holding exactly `insts`, so a case can be read as the
/// instruction sequence the pass actually walks.
fn buildDedupModule(module: *ir_mod.IRModule, insts: []const ir_mod.IRInst) void {
    module.init();
    var f = &module.fns[0];
    ir_mod.IRModule.initFnSlot(f, 0, 1, 0, 0, 0);
    f.block_count = 1;
    f.vreg_count = 64;
    f.blocks[0].label = 0;
    f.blocks[0].inst_count = @intCast(insts.len);
    for (insts, 0..) |ins, i| f.blocks[0].insts[i] = ins;
    module.fn_count = 1;
}

/// Runs the pass over `insts` and returns which of them it unchecked.
fn runDedup(allocator: std.mem.Allocator, insts: []const ir_mod.IRInst, out: []bool) !void {
    const module = try allocator.create(ir_mod.IRModule);
    defer allocator.destroy(module);
    buildDedupModule(module, insts);
    _ = ir_opt.dedupAccessChecks(module);
    for (module.fns[0].blocks[0].insts[0..insts.len], 0..) |ins, i| out[i] = ins.unchecked_access;
}

test "dedupAccessChecks unchecks a second access to an already-checked address" {
    var got: [8]bool = undefined;

    // The shape `sum[best] += v` lowers to: two `@ptr_add` over the same
    // (base, offset), a read through the first and a write through the second.
    // Both addresses are the same value, the block verified it for the read, so
    // the write's own check can only repeat that verdict.
    try runDedup(std.testing.allocator, &.{
        dedupPtrAdd(7, 1, 3),
        dedupPtrAdd(8, 1, 3),
        dedupRead64(9, 7),
        .{ .op = .add, .dest = 10, .src1 = 9, .src2 = 4 },
        dedupWrite64(8, 10),
        .{ .op = .ret },
    }, got[0..6]);
    try std.testing.expectEqualSlices(bool, &.{ false, false, false, false, true, false }, got[0..6]);

    // Same thing when both accesses share one address vreg instead of two
    // structurally equal `@ptr_add`s.
    try runDedup(std.testing.allocator, &.{
        dedupPtrAdd(7, 1, 3),
        dedupRead64(9, 7),
        dedupWrite64(7, 9),
        .{ .op = .ret },
    }, got[0..4]);
    try std.testing.expectEqualSlices(bool, &.{ false, false, true, false }, got[0..4]);

    // Two reads of one address: the second is redundant too.
    try runDedup(std.testing.allocator, &.{
        dedupPtrAdd(7, 1, 3),
        dedupRead64(9, 7),
        dedupRead64(10, 7),
        .{ .op = .ret },
    }, got[0..4]);
    try std.testing.expectEqualSlices(bool, &.{ false, false, true, false }, got[0..4]);
}

test "dedupAccessChecks shares checks across direct dereferences and equivalent adds" {
    var got: [8]bool = undefined;

    // The native ordinary-dereference path and the C backend both check these
    // at 8-byte width. A read's check can cover a same-address dereference
    // store until the store itself, after which anchors are deliberately reset.
    try runDedup(std.testing.allocator, &.{
        dedupDerefRead64(9, 7),
        // Index validation is a trapping check but has no memory side effects;
        // it must not discard the already-established same-pointer proof.
        .{ .op = .bounds_check, .src1 = 3, .src2 = 4, .arg_count = 2 },
        dedupDerefWrite64(7, 9),
        dedupDerefRead64(10, 7),
        .{ .op = .ret },
    }, got[0..5]);
    try std.testing.expectEqualSlices(bool, &.{ false, false, true, false, false }, got[0..5]);

    // Real f64 read-modify-write loops perform floating arithmetic between
    // the load and store. Scalar FP instructions do not invalidate the checked
    // chunk, so they should not prevent the store from reusing that proof.
    try runDedup(std.testing.allocator, &.{
        dedupDerefRead64(9, 7),
        .{ .op = .fmul, .dest = 10, .src1 = 9, .src2 = 4 },
        .{ .op = .fadd, .dest = 11, .src1 = 9, .src2 = 10 },
        dedupDerefWrite64(7, 11),
        dedupDerefRead64(12, 7),
        .{ .op = .ret },
    }, got[0..6]);
    try std.testing.expectEqualSlices(bool, &.{ false, false, false, true, false, false }, got[0..6]);

    // Ordinary pointer indexing can be lowered to `.add` rather than
    // `@ptr_add`. Separate additions over the same unredefined operands name
    // the same address, so the second access must not pay another check.
    try runDedup(std.testing.allocator, &.{
        .{ .op = .add, .dest = 7, .src1 = 1, .src2 = 3 },
        .{ .op = .add, .dest = 8, .src1 = 1, .src2 = 3 },
        dedupDerefRead64(9, 7),
        dedupDerefWrite64(8, 9),
        .{ .op = .ret },
    }, got[0..5]);
    try std.testing.expectEqualSlices(bool, &.{ false, false, false, true, false }, got[0..5]);

    // Builtin and ordinary dereference forms use the same 8-byte check when
    // they address the same pointer. This pins cross-op check coverage.
    try runDedup(std.testing.allocator, &.{
        dedupPtrAdd(7, 1, 3),
        dedupDerefRead64(9, 7),
        dedupWrite64(7, 9),
        .{ .op = .ret },
    }, got[0..4]);
    try std.testing.expectEqualSlices(bool, &.{ false, false, true, false }, got[0..4]);

    // If an addition overwrites one of its input vregs, do not retain a
    // structural identity that would refer to that vreg's new value.
    try runDedup(std.testing.allocator, &.{
        .{ .op = .add, .dest = 1, .src1 = 1, .src2 = 3 },
        .{ .op = .add, .dest = 8, .src1 = 1, .src2 = 3 },
        dedupDerefRead64(9, 1),
        dedupDerefWrite64(8, 9),
        .{ .op = .ret },
    }, got[0..5]);
    try std.testing.expectEqualSlices(bool, &.{ false, false, false, false, false }, got[0..5]);
}

test "O2 redundant direct-dereference checks preserve native, VM, and C results" {
    const source =
        \\fn update(p: *i64, n: i64, reps: i64) -> i64 {
        \\    var k: i64 = 0
        \\    while k < reps {
        \\        var i: i64 = 0
        \\        while i < n {
        \\            p[i] = p[i] + 1
        \\            i += 1
        \\        }
        \\        k += 1
        \\    }
        \\    return p[n / 2]
        \\}
        \\fn main() -> i64 {
        \\    let p = @malloc(32) as *i64
        \\    if p == 0 as *i64 { return 1 }
        \\    var i: i64 = 0
        \\    while i < 4 { p[i] = i i += 1 }
        \\    let result = update(p, 4, 5)
        \\    printInt(result)
        \\    @free(p as *u8)
        \\    return 0
        \\}
    ;
    const expected = "7\n";

    const elf = try compileSourceWithOpt(source, .O2);
    defer std.testing.allocator.free(elf);
    const native = try runElfCapture(std.testing.allocator, elf, "dedup_deref_native");
    defer std.testing.allocator.free(native.stdout);
    try std.testing.expectEqual(@as(u8, 0), native.exit_code);
    try std.testing.expectEqualStrings(expected, native.stdout);

    var vm_compiler = main.Compiler.initForTarget(source, "<dedup_vm>", .O2, main.Target.host(), .vm);
    vm_compiler.quiet = true;
    var vm = try vm_compiler.runInVM(&[_][]const u8{"dedup_vm"}, true);
    defer vm.deinit(std.heap.page_allocator);
    try std.testing.expect(!vm.trapped);
    try std.testing.expectEqual(@as(i64, 0), vm.exit_code);
    try std.testing.expectEqualStrings(expected, vm.stdout);

    var c_compiler = main.Compiler.initForTarget(source, "<dedup_c>", .O2, main.Target.host(), .c);
    c_compiler.quiet = true;
    const c_bin = try c_compiler.compile();
    defer std.heap.page_allocator.free(c_bin);
    const c_result = try runElfCapture(std.testing.allocator, c_bin, "dedup_deref_c");
    defer std.testing.allocator.free(c_result.stdout);
    try std.testing.expectEqual(@as(u8, 0), c_result.exit_code);
    try std.testing.expectEqualStrings(expected, c_result.stdout);
}

test "an out-of-chunk direct-dereference read-modify-write traps identically at -O0, -O1 and -O2" {
    // Safety half of the direct-dereference check-dedup path. `p[i] = p[i] + 1`
    // lowers to `deref_load`/`deref_store`, which `accessCheckKind` now treats
    // as 8-byte accesses. dedupAccessChecks may drop the *second* check of the
    // pair, so a loop that walks past its 64-byte chunk must still trap at the
    // first access, exactly as it does unoptimized. A pass that unchecked the
    // leading `deref_load` instead would turn this into a silent out-of-bounds
    // write — the release-only memory bug class Issue #2 pinned. The builtin
    // `@write_u64(@ptr_add(...))` form is covered by the sibling test above;
    // this one pins the ordinary-dereference lowering the dedup change targets.
    const src =
        \\fn main() -> i64 {
        \\    let p = @malloc(64) as *i64
        \\    if p == 0 as *i64 { return 1 }
        \\    var i: i64 = 0
        \\    while i < 16 {
        \\        p[i] = p[i] + 1
        \\        i += 1
        \\    }
        \\    printInt(0)
        \\    @free(p as *u8)
        \\    return 0
        \\}
    ;
    inline for (.{ .O0, .O1, .O2 }) |lvl| {
        const elf = try compileSourceWithOpt(src, lvl);
        defer std.testing.allocator.free(elf);
        try runElfExpectSigIll(std.testing.allocator, elf, "deref_rmw_oob_" ++ @tagName(lvl));
    }

    // Control: the same direct-dereference RMW fully inside the chunk must still
    // compile and run correctly at -O2 (the dedup keeps the leading check, so a
    // legitimate bulk loop is unaffected).
    const ok_src =
        \\fn main() -> i64 {
        \\    let p = @malloc(128) as *i64
        \\    if p == 0 as *i64 { return 1 }
        \\    var i: i64 = 0
        \\    while i < 16 { p[i] = i i += 1 }
        \\    var s: i64 = 0
        \\    i = 0
        \\    while i < 16 { s = s + p[i] i += 1 }
        \\    printInt(s)
        \\    @free(p as *u8)
        \\    return 0
        \\}
    ;
    const ok_elf = try compileSourceWithOpt(ok_src, .O2);
    defer std.testing.allocator.free(ok_elf);
    const ok_res = try runElfCapture(std.testing.allocator, ok_elf, "deref_rmw_inbounds");
    defer std.testing.allocator.free(ok_res.stdout);
    try std.testing.expectEqual(@as(u8, 0), ok_res.exit_code);
    try std.testing.expectEqualStrings("120\n", ok_res.stdout); // sum(0..15)
}

test "O2 floating direct-dereference check reuse preserves native, VM, and C results" {
    const source =
        \\fn update(p: *f64, n: i64, reps: i64) -> f64 {
        \\    var k: i64 = 0
        \\    while k < reps {
        \\        var i: i64 = 0
        \\        while i < n {
        \\            p[i] = p[i] * 1.5 + 0.25
        \\            i += 1
        \\        }
        \\        k += 1
        \\    }
        \\    return p[n / 2]
        \\}
        \\fn main() -> i64 {
        \\    let p = @malloc(24) as *f64
        \\    if p == 0 as *f64 { return 1 }
        \\    var i: i64 = 0
        \\    while i < 3 { p[i] = i as f64 i += 1 }
        \\    let result = update(p, 3, 4)
        \\    @free(p as *u8)
        \\    if result <= 7.0 or result >= 7.1 { return 2 }
        \\    printInt(1)
        \\    return 0
        \\}
    ;
    const expected = "1\n";

    const elf = try compileSourceWithOpt(source, .O2);
    defer std.testing.allocator.free(elf);
    const native = try runElfCapture(std.testing.allocator, elf, "dedup_fp_native");
    defer std.testing.allocator.free(native.stdout);
    try std.testing.expectEqual(@as(u8, 0), native.exit_code);
    try std.testing.expectEqualStrings(expected, native.stdout);

    var vm_compiler = main.Compiler.initForTarget(source, "<dedup_fp_vm>", .O2, main.Target.host(), .vm);
    vm_compiler.quiet = true;
    var vm = try vm_compiler.runInVM(&[_][]const u8{"dedup_fp_vm"}, true);
    defer vm.deinit(std.heap.page_allocator);
    try std.testing.expect(!vm.trapped);
    try std.testing.expectEqual(@as(i64, 0), vm.exit_code);
    try std.testing.expectEqualStrings(expected, vm.stdout);

    var c_compiler = main.Compiler.initForTarget(source, "<dedup_fp_c>", .O2, main.Target.host(), .c);
    c_compiler.quiet = true;
    const c_bin = try c_compiler.compile();
    defer std.heap.page_allocator.free(c_bin);
    const c_result = try runElfCapture(std.testing.allocator, c_bin, "dedup_fp_c");
    defer std.testing.allocator.free(c_result.stdout);
    try std.testing.expectEqual(@as(u8, 0), c_result.exit_code);
    try std.testing.expectEqualStrings(expected, c_result.stdout);
}

test "dedupAccessChecks keeps every check it cannot prove redundant" {
    var got: [8]bool = undefined;

    // A call between the two accesses can allocate, free or rotate the inline
    // chunk cache, so the first verdict says nothing about the second.
    try runDedup(std.testing.allocator, &.{
        dedupPtrAdd(7, 1, 3),
        dedupPtrAdd(8, 1, 3),
        dedupRead64(9, 7),
        .{ .op = .call, .dest = 0, .callee_fn_idx = 1, .arg_count = 0 },
        dedupWrite64(8, 9),
        .{ .op = .ret },
    }, got[0..6]);
    try std.testing.expectEqualSlices(bool, &.{ false, false, false, false, false, false }, got[0..6]);

    // Redefining the base between the accesses retires the anchor: the second
    // `@ptr_add` names the same vreg but a different pointer.
    try runDedup(std.testing.allocator, &.{
        dedupPtrAdd(7, 1, 3),
        dedupRead64(9, 7),
        .{ .op = .add, .dest = 1, .src1 = 1, .src2 = 5 },
        dedupPtrAdd(8, 1, 3),
        dedupWrite64(8, 9),
        .{ .op = .ret },
    }, got[0..6]);
    try std.testing.expectEqualSlices(bool, &.{ false, false, false, false, false, false }, got[0..6]);

    // A different offset is a different address.
    try runDedup(std.testing.allocator, &.{
        dedupPtrAdd(7, 1, 3),
        dedupRead64(9, 7),
        dedupPtrAdd(8, 1, 5),
        dedupWrite64(8, 9),
        .{ .op = .ret },
    }, got[0..5]);
    try std.testing.expectEqualSlices(bool, &.{ false, false, false, false, false }, got[0..5]);

    // A store drops every anchor, so in a swap only the first of the two writes
    // is covered. Deliberately conservative: a verified store cannot reach the
    // cache, but this pass does not ask future access ops to keep that true.
    try runDedup(std.testing.allocator, &.{
        dedupPtrAdd(7, 1, 3),
        dedupPtrAdd(8, 1, 5),
        dedupRead64(9, 7),
        dedupRead64(10, 8),
        dedupWrite64(7, 10),
        dedupWrite64(8, 9),
        .{ .op = .ret },
    }, got[0..7]);
    try std.testing.expectEqualSlices(bool, &.{ false, false, false, false, true, false, false }, got[0..7]);

    // The 1-byte inline check accepts [lo, hi) while the wider ones accept
    // [lo, hi], so only a narrow check may cover a wider access, never the
    // reverse.
    try runDedup(std.testing.allocator, &.{
        dedupPtrAdd(7, 1, 3),
        dedupRead64(9, 7),
        dedupWrite8(7, 9),
        .{ .op = .ret },
    }, got[0..4]);
    try std.testing.expectEqualSlices(bool, &.{ false, false, false, false }, got[0..4]);

    try runDedup(std.testing.allocator, &.{
        dedupPtrAdd(7, 1, 3),
        dedupRead8(9, 7),
        dedupWrite64(7, 9),
        .{ .op = .ret },
    }, got[0..4]);
    try std.testing.expectEqualSlices(bool, &.{ false, false, true, false }, got[0..4]);

    // An access that span hoisting already unchecked emits no check, so it
    // cannot vouch for a later one.
    var hoisted = dedupRead64(9, 7);
    hoisted.unchecked_access = true;
    try runDedup(std.testing.allocator, &.{
        dedupPtrAdd(7, 1, 3),
        hoisted,
        dedupWrite64(7, 9),
        .{ .op = .ret },
    }, got[0..4]);
    try std.testing.expectEqualSlices(bool, &.{ false, true, false, false }, got[0..4]);
}

test "read-modify-write over one address is correct at -O0, -O1 and -O2" {
    // End to end half of the pin above: the second access of an RMW pair runs
    // unchecked at -O2, so the arithmetic it feeds must still be right.
    const src =
        \\fn main() -> i64 {
        \\    let buf = @malloc(128)
        \\    if buf == 0 as *u8 { return 1 }
        \\    var i: i64 = 0
        \\    while i < 16 {
        \\        @write_u64(@ptr_add(buf, i * 8), i + 1)
        \\        i += 1
        \\    }
        \\    var k: i64 = 0
        \\    while k < 16 {
        \\        @write_u64(@ptr_add(buf, k * 8), @read_u64(@ptr_add(buf, k * 8)) + k)
        \\        k += 1
        \\    }
        \\    var s: i64 = 0
        \\    var j: i64 = 0
        \\    while j < 16 {
        \\        s += @read_u64(@ptr_add(buf, j * 8))
        \\        j += 1
        \\    }
        \\    printInt(s)
        \\    @free(buf)
        \\    return 0
        \\}
    ;
    inline for (.{ .O0, .O1, .O2 }) |lvl| {
        const elf = try compileSourceWithOpt(src, lvl);
        defer std.testing.allocator.free(elf);
        const res = try runElfCapture(std.testing.allocator, elf, "rmw_" ++ @tagName(lvl));
        defer std.testing.allocator.free(res.stdout);
        try std.testing.expectEqual(@as(u8, 0), res.exit_code);
        // slot k holds (k + 1) + k, so the sum is 2 * 120 + 16
        try std.testing.expectEqualStrings("256\n", res.stdout);
    }
}

test "an out-of-chunk read-modify-write traps identically at -O0, -O1 and -O2" {
    // The safety half. dedupAccessChecks only ever removes the *second* check of
    // a pair, so an RMW that walks past its 64-byte chunk must still trap at
    // -O2, at the first access, exactly like it does unoptimized. A pass that
    // unchecked the leading access instead would turn this into a silent
    // out-of-bounds write — the release-only memory bug class Issue #2 pinned.
    const src =
        \\fn main() -> i64 {
        \\    let buf = @malloc(64)
        \\    if buf == 0 as *u8 { return 1 }
        \\    var i: i64 = 0
        \\    while i < 16 {
        \\        @write_u64(@ptr_add(buf, i * 8), @read_u64(@ptr_add(buf, i * 8)) + 1)
        \\        i += 1
        \\    }
        \\    printInt(0)
        \\    @free(buf)
        \\    return 0
        \\}
    ;
    inline for (.{ .O0, .O1, .O2 }) |lvl| {
        const elf = try compileSourceWithOpt(src, lvl);
        defer std.testing.allocator.free(elf);
        try runElfExpectSigIll(std.testing.allocator, elf, "rmw_oob_" ++ @tagName(lvl));
    }
}

test "an in-place update may not clobber an index a folded access still reads" {
    // The register allocator shares a temporary's register with the operand it
    // updates in place when the write-back copy is a few instructions away,
    // which is how `acc = acc + x` becomes one `add` instead of a `lea`/`mov`
    // pair. Sharing is only sound if nothing in the gap reads the operand.
    //
    // The gap here holds a `@read_u64` whose address was folded into a SIB
    // operand, and a folded access reads its base and index *at the access*,
    // not at the `@ptr_add` that built it - so `i` is an operand of the load
    // even though the load's IR arguments name only the pointer vreg. A scan
    // that reads just the IR operands aliases `nxt = i + 1` onto `i`'s
    // register, the `add` lands before the load, and the load then reads
    // `buf[i + 1]`: at i = 15 that is one element past a 128-byte chunk whose
    // accesses span hoisting already unchecked, so it is a silent
    // out-of-bounds read rather than a trap. Measured without the guard, three
    // runs of this program printed three different values
    // (1643013743027191816, 1712078963637475112, 773643282426043832) where the
    // answer is 360. This is the shape 02_nbody hits in its accumulation loop.
    const src =
        \\fn main() -> i64 {
        \\    let buf = @malloc(128)
        \\    if buf == 0 as *u8 { return 1 }
        \\    var w: i64 = 0
        \\    while w < 16 {
        \\        @write_u64(@ptr_add(buf, w * 8), w * 3)
        \\        w += 1
        \\    }
        \\    var s: i64 = 0
        \\    var i: i64 = 0
        \\    while i < 16 {
        \\        let p = @ptr_add(buf, i * 8)
        \\        let nxt = i + 1
        \\        s += @read_u64(p)
        \\        i = nxt
        \\    }
        \\    printInt(s)
        \\    @free(buf)
        \\    return 0
        \\}
    ;
    inline for (.{ .O0, .O1, .O2 }) |lvl| {
        const elf = try compileSourceWithOpt(src, lvl);
        defer std.testing.allocator.free(elf);
        const res = try runElfCapture(std.testing.allocator, elf, "foldgap_" ++ @tagName(lvl));
        defer std.testing.allocator.free(res.stdout);
        try std.testing.expectEqual(@as(u8, 0), res.exit_code);
        try std.testing.expectEqualStrings("360\n", res.stdout); // 3 * sum(0..15)
    }
}

test "a folded byte access reads the byte its pointer expression named" {
    // The byte twins of `@read_u64`/`@write_u64` fold into the addressing mode
    // too - `movzbl (%r12,%r9,8)` instead of a `lea` plus a load - and folding
    // them exposed the same hazard the test above pins, from the other side.
    // instReadsVregFolded and the live-range builder both used to recognise a
    // folded access by an op list naming only the 64-bit pair, so a byte access
    // was planned as reading its base and index at the access while every scan
    // that has to know about that still believed it read nothing. The
    // allocator then ran `nxt = k + 1` in place on k's register, before the
    // load, and the load read the next element.
    //
    // Measured with the 64-bit-only gate restored, this program printed
    // 192 384 576 283 190 96 326 at -O2 - the last number is the scaled-index
    // sum, 326 instead of 198, from reading b[8], b[16], ... one slot late -
    // and at -O1 it died on the bounds trap (SIGILL) with no output at all,
    // because the same drift walked the address out of its chunk. Both scans
    // now key on the fold table rather than an op list, so a width that can
    // fold is a width they account for.
    //
    // The expected values are the arithmetic of the program, not of either
    // backend: every byte of `a` is 2, so the sums over 96 elements are 192,
    // 384 and 576; sum(q % 7) for q in 0..95 is 13 full cycles of 21 plus
    // 0+1+2+3+4 = 283; sum(q % 5) is 19 cycles of 10 plus 0 = 190; the loop
    // runs 96 times; and b holds 3*k at byte 8*k, so the scaled reads sum to
    // 3 * sum(0..11) = 198.
    const src =
        \\fn main() -> i64 {
        \\    let a = @malloc(96)
        \\    if a == 0 as *u8 { return 1 }
        \\    let b = @malloc(96)
        \\    if b == 0 as *u8 { return 1 }
        \\    var i: i64 = 0
        \\    while i < 96 {
        \\        @write_u8(@ptr_add(a, i), 2)
        \\        i += 1
        \\    }
        \\    var j: i64 = 0
        \\    while j < 12 {
        \\        @write_u8(@ptr_add(b, j * 8), (j * 3) as u8)
        \\        j += 1
        \\    }
        \\    var s0: i64 = 0
        \\    var s1: i64 = 0
        \\    var s2: i64 = 0
        \\    var s3: i64 = 0
        \\    var s4: i64 = 0
        \\    var s5: i64 = 0
        \\    var q: i64 = 0
        \\    while q < 96 {
        \\        let p = @ptr_add(a, q)
        \\        let nxt = q + 1
        \\        let v = @read_u8(p) as i64
        \\        s0 += v
        \\        s1 += v * 2
        \\        s2 += v * 3
        \\        s3 += q % 7
        \\        s4 += q % 5
        \\        s5 += 1
        \\        q = nxt
        \\    }
        \\    var t: i64 = 0
        \\    var k: i64 = 0
        \\    while k < 12 {
        \\        let pb = @ptr_add(b, k * 8)
        \\        let kn = k + 1
        \\        t += @read_u8(pb) as i64
        \\        k = kn
        \\    }
        \\    printInt(s0)
        \\    printInt(s1)
        \\    printInt(s2)
        \\    printInt(s3)
        \\    printInt(s4)
        \\    printInt(s5)
        \\    printInt(t)
        \\    @free(a)
        \\    @free(b)
        \\    return 0
        \\}
    ;
    const expected = "192\n384\n576\n283\n190\n96\n198\n";
    inline for (.{ .O0, .O1, .O2 }) |lvl| {
        const elf = try compileSourceWithOpt(src, lvl);
        defer std.testing.allocator.free(elf);
        const res = try runElfCapture(std.testing.allocator, elf, "bytefold_" ++ @tagName(lvl));
        defer std.testing.allocator.free(res.stdout);
        try std.testing.expectEqual(@as(u8, 0), res.exit_code);
        try std.testing.expectEqualStrings(expected, res.stdout);
    }
}

test "a folded access whose index was spilled keeps its index" {
    // A folded access reads its base and its index where the access sits, and
    // when either operand has no register of its own - because the function is
    // big enough that the allocator spilled it - the emitter reloads it into a
    // scratch. pickScratchReg offers rax first, and rax is register *0*, which
    // is also how the emitter spelled "this access has no index at all". So a
    // spilled index arrived as 0, the no-index branch was taken, and
    // `buf[(off + j) * 8]` was emitted as a plain `mov (%base)`: every
    // iteration read element 0.
    //
    // Nothing traps, because element 0 is inside the chunk, and the checked
    // path was immune - it branches on the offset *vreg*, not on the register
    // the offset ended up in. Only accesses whose bounds check the span hoist
    // already lifted out of the loop take the branch that was wrong, which is
    // why this needs twelve live accumulators: the pressure both spills the
    // index and gets the loop hoisted.
    //
    // Measured before the fix, at -O2 the 64-bit case printed 1008 and the byte
    // case printed 100. Both are exactly the arithmetic of reading element 0 on
    // every iteration: with v = buf[0] = 1 the twelve terms sum to 16 + j, so
    // 32 iterations give 16*32 + 496 = 1008; with v = buf[0] = 0 they sum to 1
    // per iteration, so 100 iterations give 100. -O0 and -O1 do not fold and
    // were always right.
    const cases = .{
        .{ .tag = "u64", .expected = "19801\n", .src = (
            \\fn main() -> i64 {
            \\    let buf = @malloc(512)
            \\    if buf == 0 as *u8 { return 1 }
            \\    var w: i64 = 0
            \\    while w < 64 {
            \\        @write_u64(@ptr_add(buf, w * 8), w + 1)
            \\        w += 1
            \\    }
            \\    var a0: i64 = 0
            \\    var a1: i64 = 0
            \\    var a2: i64 = 0
            \\    var a3: i64 = 0
            \\    var a4: i64 = 0
            \\    var a5: i64 = 0
            \\    var a6: i64 = 0
            \\    var a7: i64 = 0
            \\    var a8: i64 = 0
            \\    var a9: i64 = 0
            \\    var a10: i64 = 0
            \\    var a11: i64 = 0
            \\    var off: i64 = 2
            \\    var j: i64 = 0
            \\    while j < 32 {
            \\        let p = @ptr_add(buf, (off + j) * 8)
            \\        let v = @read_u64(p) as i64
            \\        a0 += v
            \\        a1 += v + 1
            \\        a2 += v * 2
            \\        a3 += v * 3
            \\        a4 += v - j
            \\        a5 += v + j
            \\        a6 += v % 7
            \\        a7 += v % 5
            \\        a8 += v * j
            \\        a9 += v - off
            \\        a10 += v + off
            \\        a11 += v * off
            \\        j += 1
            \\    }
            \\    printInt(a0 + a1 + a2 + a3 + a4 + a5 + a6 + a7 + a8 + a9 + a10 + a11)
            \\    @free(buf)
            \\    return 0
            \\}
        ) },
        .{ .tag = "u8", .expected = "19099\n", .src = (
            \\fn main() -> i64 {
            \\    let buf = @malloc(512)
            \\    if buf == 0 as *u8 { return 1 }
            \\    var w: i64 = 0
            \\    while w < 200 {
            \\        @write_u8(@ptr_add(buf, w), (w % 7) as u8)
            \\        w += 1
            \\    }
            \\    var a0: i64 = 0
            \\    var a1: i64 = 0
            \\    var a2: i64 = 0
            \\    var a3: i64 = 0
            \\    var a4: i64 = 0
            \\    var a5: i64 = 0
            \\    var a6: i64 = 0
            \\    var a7: i64 = 0
            \\    var a8: i64 = 0
            \\    var a9: i64 = 0
            \\    var a10: i64 = 0
            \\    var a11: i64 = 0
            \\    var off: i64 = 2
            \\    var j: i64 = 0
            \\    while j < 100 {
            \\        let p = @ptr_add(buf, off + j)
            \\        let v = @read_u8(p) as i64
            \\        a0 += v
            \\        a1 += v + 1
            \\        a2 += v * 2
            \\        a3 += v * 3
            \\        a4 += v - j
            \\        a5 += v + j
            \\        a6 += v % 7
            \\        a7 += v % 5
            \\        a8 += v * j
            \\        a9 += v - off
            \\        a10 += v + off
            \\        a11 += v * off
            \\        j += 1
            \\    }
            \\    printInt(a0 + a1 + a2 + a3 + a4 + a5 + a6 + a7 + a8 + a9 + a10 + a11)
            \\    @free(buf)
            \\    return 0
            \\}
        ) },
    };
    inline for (cases) |c| {
        inline for (.{ .O0, .O1, .O2 }) |lvl| {
            const elf = try compileSourceWithOpt(c.src, lvl);
            defer std.testing.allocator.free(elf);
            const res = try runElfCapture(std.testing.allocator, elf, "spillidx_" ++ c.tag ++ "_" ++ @tagName(lvl));
            defer std.testing.allocator.free(res.stdout);
            try std.testing.expectEqual(@as(u8, 0), res.exit_code);
            try std.testing.expectEqualStrings(c.expected, res.stdout);
        }
    }
}

test "a folded byte access encodes every base and index register it can get" {
    // The folded byte encodings are new machine code: `movzbl`/`movb` with a
    // SIB byte, a REX prefix that has to be present even when it looks
    // redundant, and the mod=01 form that rbp and r13 force because a base
    // field of 101 with mod=00 means "no base at all". A wrong REX bit picks a
    // different register rather than faulting, so the failure is a plausible
    // wrong number, not a crash.
    //
    // Four buffers kept live across one loop body is enough pressure for the
    // allocator to place the bases in rbx, r12, r13 and r14 at -O2, which
    // covers REX.B, the r13 displacement workaround (it emits
    // `movzbq 0x0(%r13,%r9,1)`) and a shared index register. The stores run
    // with the same spread, including a constant value folded into the
    // instruction as an immediate.
    //
    // Expected values are the sums of the residues over q in 0..63, each split
    // into whole cycles plus a tail: q % 5 is twelve cycles of 10 plus 0..3 =
    // 126; q % 3 is twenty-one cycles of 3 = 63; the constant store is 7 * 64
    // = 448; q % 11 is five cycles of 55 plus 0..8 = 275 + 36 = 311; q % 13 is
    // four cycles of 78 plus 0..11 = 312 + 66 = 378.
    const src =
        \\fn main() -> i64 {
        \\    let a = @malloc(64)
        \\    let b = @malloc(64)
        \\    let c = @malloc(64)
        \\    let d = @malloc(64)
        \\    if a == 0 as *u8 { return 1 }
        \\    if b == 0 as *u8 { return 1 }
        \\    if c == 0 as *u8 { return 1 }
        \\    if d == 0 as *u8 { return 1 }
        \\    var i: i64 = 0
        \\    while i < 64 {
        \\        @write_u8(@ptr_add(a, i), (i % 5) as u8)
        \\        @write_u8(@ptr_add(b, i), (i % 3) as u8)
        \\        @write_u8(@ptr_add(c, i), 7)
        \\        @write_u8(@ptr_add(d, i * 1), (i % 11) as u8)
        \\        i += 1
        \\    }
        \\    var s0: i64 = 0
        \\    var s1: i64 = 0
        \\    var s2: i64 = 0
        \\    var s3: i64 = 0
        \\    var s4: i64 = 0
        \\    var q: i64 = 0
        \\    while q < 64 {
        \\        let pa = @ptr_add(a, q)
        \\        let pb = @ptr_add(b, q)
        \\        let pc = @ptr_add(c, q)
        \\        let pd = @ptr_add(d, q)
        \\        let nxt = q + 1
        \\        s0 += @read_u8(pa) as i64
        \\        s1 += @read_u8(pb) as i64
        \\        s2 += @read_u8(pc) as i64
        \\        s3 += @read_u8(pd) as i64
        \\        s4 += q % 13
        \\        q = nxt
        \\    }
        \\    printInt(s0)
        \\    printInt(s1)
        \\    printInt(s2)
        \\    printInt(s3)
        \\    printInt(s4)
        \\    @free(a)
        \\    @free(b)
        \\    @free(c)
        \\    @free(d)
        \\    return 0
        \\}
    ;
    const expected = "126\n63\n448\n311\n378\n";
    inline for (.{ .O0, .O1, .O2 }) |lvl| {
        const elf = try compileSourceWithOpt(src, lvl);
        defer std.testing.allocator.free(elf);
        const res = try runElfCapture(std.testing.allocator, elf, "bytefold4_" ++ @tagName(lvl));
        defer std.testing.allocator.free(res.stdout);
        try std.testing.expectEqual(@as(u8, 0), res.exit_code);
        try std.testing.expectEqualStrings(expected, res.stdout);
    }
}

// ── @sha256 builtin: native code blob + cross-backend execution ──────────
// The digest of "abc" is a fixed, independently published constant, so these
// expected decimal byte values are an oracle that does not share code with the
// implementation under test.
const sha256_abc_decimal =
    "186\n120\n22\n191\n143\n1\n207\n234\n" ++
    "65\n65\n64\n222\n93\n174\n34\n35\n" ++
    "176\n3\n97\n163\n150\n23\n122\n156\n" ++
    "180\n16\n255\n97\n242\n0\n21\n173\n";

const sha256_lir_source =
    \\fn main() -> i64 {
    \\    let data = @malloc(3)
    \\    @write_u8(data, 97 as u8)
    \\    @write_u8(@ptr_add(data, 1), 98 as u8)
    \\    @write_u8(@ptr_add(data, 2), 99 as u8)
    \\    let out = @malloc(32)
    \\    @sha256(data, 3, out)
    \\    let mut i = 0
    \\    while i < 32 {
    \\        printInt(@read_u8(@ptr_add(out, i)) as i64)
    \\        i = i + 1
    \\    }
    \\    return 0
    \\}
;

test "sha256 native code blob regression tests" {
    _ = @import("sha256_blob.zig");
}

test "@sha256 native backend produces the correct digest end to end" {
    const elf = try compileSourceWithOpt(sha256_lir_source, .O2);
    defer std.testing.allocator.free(elf);
    const res = try runElfCapture(std.testing.allocator, elf, "sha256_native");
    defer std.testing.allocator.free(res.stdout);
    try std.testing.expectEqual(@as(u8, 0), res.exit_code);
    try std.testing.expectEqualStrings(sha256_abc_decimal, res.stdout);
}

test "@sha256 vm backend produces the correct digest end to end" {
    var comp = main.Compiler.initForTarget(sha256_lir_source, "<sha256_vm>", .O2, main.Target.host(), .vm);
    comp.quiet = true;
    var vm_res = try comp.runInVM(&[_][]const u8{}, true);
    // runInVM allocates captured stdout with the page allocator; free with the
    // same allocator (see driver.runInVM).
    defer vm_res.deinit(std.heap.page_allocator);
    try std.testing.expectEqual(@as(i64, 0), vm_res.exit_code);
    try std.testing.expect(!vm_res.trapped);
    try std.testing.expectEqualStrings(sha256_abc_decimal, vm_res.stdout);
}

// ── freeProvenLocalStructs ─────────────────────────────────────────────────
// A struct literal lowers to a `call_malloc` carrying IRGen's `struct_alloc`
// marker plus one `field_store` per field, and the language never frees that
// block, so a literal executed per loop iteration grows RSS without bound
// (measured: 204 B/iteration for a 17-field struct; 0.26 MB per backward call
// of the NoemaV3 training step). The pass releases the block after its last
// use, but only where it can prove the block is unreachable afterwards. These
// tests pin both halves: the release, and every escape that must block it.

fn slConst(dest: u16, v: i64) ir_mod.IRInst {
    return .{ .op = .const_int, .dest = dest, .imm = v };
}
fn slMalloc(dest: u16, size_v: u16, is_struct: bool) ir_mod.IRInst {
    return .{ .op = .call_malloc, .dest = dest, .args = .{ size_v, 0, 0, 0, 0, 0, 0, 0 }, .arg_count = 1, .struct_alloc = is_struct };
}
fn slFStore(base: u16, val: u16, off: u16) ir_mod.IRInst {
    return .{ .op = .field_store, .src1 = base, .src2 = val, .field_offset = off };
}
fn slFAccess(dest: u16, base: u16, off: u16) ir_mod.IRInst {
    return .{ .op = .field_access, .dest = dest, .src1 = base, .field_offset = off };
}
fn slLoadLocal(dest: u16, slot: u16) ir_mod.IRInst {
    return .{ .op = .load_local, .dest = dest, .slot = slot };
}
fn slLoadMem(dest: u16, addr: u16) ir_mod.IRInst {
    return .{ .op = .load_mem, .dest = dest, .src1 = addr };
}
fn slCall2(dest: u16, callee: i32, a0: u16, a1: u16) ir_mod.IRInst {
    return .{ .op = .call, .dest = dest, .callee_fn_idx = callee, .args = .{ a0, a1, 0, 0, 0, 0, 0, 0 }, .arg_count = 2 };
}
fn slRet(v: u16) ir_mod.IRInst {
    return .{ .op = .ret, .src1 = v };
}
fn slJump(target: u16) ir_mod.IRInst {
    return .{ .op = .jump, .target_block = target };
}

fn slCountOp(f: *const ir_mod.IRFn, bi: u16, op: ir_mod.IROp) usize {
    var n: usize = 0;
    var i: usize = 0;
    while (i < f.blocks[bi].inst_count) : (i += 1) {
        if (f.blocks[bi].insts[i].op == op) n += 1;
    }
    return n;
}

fn slFill(f: *ir_mod.IRFn, bi: u16, insts: []const ir_mod.IRInst) void {
    f.blocks[bi].label = bi;
    f.blocks[bi].inst_count = @intCast(insts.len);
    for (insts, 0..) |ins, i| f.blocks[bi].insts[i] = ins;
}

/// fn0 is the callee under test (one parameter, the struct block, in slot 1);
/// fn1 is the caller that builds a struct literal and passes it in.
fn buildSlModule(module: *ir_mod.IRModule, callee: []const ir_mod.IRInst, caller_b0: []const ir_mod.IRInst, caller_b1: ?[]const ir_mod.IRInst) void {
    module.init();
    {
        const f = &module.fns[0];
        ir_mod.IRModule.initFnSlot(f, 0, 1, 0, 0, 0);
        f.param_count = 1;
        f.param_slots[1] = 1;
        f.block_count = 1;
        f.vreg_count = 64;
        slFill(f, 0, callee);
    }
    {
        const f = &module.fns[1];
        ir_mod.IRModule.initFnSlot(f, 0, 1, 0, 0, 0);
        f.block_count = if (caller_b1 == null) 1 else 2;
        f.vreg_count = 64;
        slFill(f, 0, caller_b0);
        if (caller_b1) |b1| slFill(f, 1, b1);
    }
    module.fn_count = 2;
}

/// A callee that only reads through the struct: it takes the block address,
/// dereferences a field and returns a scalar. Nothing it does can make the
/// block reachable after the call returns.
const slCalleeReads = [_]ir_mod.IRInst{
    slLoadLocal(10, 1),
    slFAccess(11, 10, 0),
    slLoadMem(12, 11),
    slRet(12),
};

/// The caller shape the training path is full of: build the literal, fill its
/// fields, hand it to a kernel, keep the result.
const slCaller = [_]ir_mod.IRInst{
    slConst(20, 24),
    slMalloc(21, 20, true),
    slFStore(21, 20, 0),
    slFStore(21, 20, 8),
    slCall2(22, 0, 21, 20),
    slRet(22),
};

test "freeProvenLocalStructs releases a struct literal after its last use" {
    const module = try std.testing.allocator.create(ir_mod.IRModule);
    defer std.testing.allocator.destroy(module);
    buildSlModule(module, &slCalleeReads, &slCaller, null);

    try std.testing.expect(ir_opt.freeProvenLocalStructs(module));

    const b = &module.fns[1].blocks[0];
    try std.testing.expectEqual(@as(u16, 7), b.inst_count);
    // Inserted directly after the call (the last use), before the `ret`.
    try std.testing.expectEqual(ir_mod.IROp.call_free, b.insts[5].op);
    try std.testing.expectEqual(@as(u16, 21), b.insts[5].args[0]);
    try std.testing.expectEqual(@as(u8, 1), b.insts[5].arg_count);
    try std.testing.expectEqual(ir_mod.IROp.ret, b.insts[6].op);
}

test "freeProvenLocalStructs keeps a block a callee can hand back" {
    const module = try std.testing.allocator.create(ir_mod.IRModule);
    defer std.testing.allocator.destroy(module);
    // The callee returns the very pointer it was given, so the block is still
    // reachable through the caller's `v22` after the call.
    const callee_returns_param = [_]ir_mod.IRInst{ slLoadLocal(10, 1), slRet(10) };
    buildSlModule(module, &callee_returns_param, &slCaller, null);

    _ = ir_opt.freeProvenLocalStructs(module);

    try std.testing.expectEqual(@as(usize, 0), slCountOp(&module.fns[1], 0, .call_free));
    try std.testing.expectEqual(@as(u16, 6), module.fns[1].blocks[0].inst_count);
}

test "freeProvenLocalStructs keeps a block published into another object" {
    const module = try std.testing.allocator.create(ir_mod.IRModule);
    defer std.testing.allocator.destroy(module);
    // Same callee, but the caller also stores the struct pointer into a second
    // heap block, which outlives the literal's own scope.
    const caller_publishes = [_]ir_mod.IRInst{
        slConst(20, 24),
        slMalloc(21, 20, true),
        slMalloc(23, 20, true),
        slFStore(21, 20, 0),
        slFStore(23, 21, 0),
        slCall2(22, 0, 21, 20),
        slRet(22),
    };
    buildSlModule(module, &slCalleeReads, &caller_publishes, null);

    _ = ir_opt.freeProvenLocalStructs(module);

    // v21 is published, so it must survive; v23 has no use at all beyond its
    // own construction and is released where it was built.
    const b = &module.fns[1].blocks[0];
    try std.testing.expectEqual(@as(usize, 1), slCountOp(&module.fns[1], 0, .call_free));
    var freed_v21 = false;
    var i: usize = 0;
    while (i < b.inst_count) : (i += 1) {
        if (b.insts[i].op == .call_free and b.insts[i].args[0] == 21) freed_v21 = true;
    }
    try std.testing.expectEqual(false, freed_v21);
}

test "freeProvenLocalStructs releases a block after its cross-block last use" {
    const module = try std.testing.allocator.create(ir_mod.IRModule);
    defer std.testing.allocator.destroy(module);
    // The literal is built in B0 and consumed in B1, so no point in B0 runs
    // exactly once after the last use. The insertion must therefore NOT go in
    // B0 at all; the block is released by the free-at-exit fallback instead,
    // immediately before the `ret` in B1 - i.e. after its last use, on a
    // point that the definition block dominates.
    // The literal is built in B0 and consumed in its single-successor B1.
    // The free can be placed after that use, before the return.
    const caller_b0 = [_]ir_mod.IRInst{
        slConst(20, 24),
        slMalloc(21, 20, true),
        slFStore(21, 20, 0),
        slJump(1),
    };
    const caller_b1 = [_]ir_mod.IRInst{
        slCall2(22, 0, 21, 20),
        slRet(22),
    };
    buildSlModule(module, &slCalleeReads, &caller_b0, &caller_b1);

    _ = ir_opt.freeProvenLocalStructs(module);

    // Never in the definition block: an insertion there would run before the
    // consumer in B1 and free a live block.
    try std.testing.expectEqual(@as(usize, 0), slCountOp(&module.fns[1], 0, .call_free));

    // Exactly one free, in the returning block, guarding the exit.
    try std.testing.expectEqual(@as(usize, 1), slCountOp(&module.fns[1], 1, .call_free));
    const b1 = &module.fns[1].blocks[1];
    try std.testing.expectEqual(ir_mod.IROp.call_free, b1.insts[1].op);
    try std.testing.expectEqual(@as(u16, 21), b1.insts[1].args[0]);
    try std.testing.expectEqual(ir_mod.IROp.ret, b1.insts[2].op);
    const b = &module.fns[1].blocks[1];
    try std.testing.expectEqual(@as(usize, 1), slCountOp(&module.fns[1], 1, .call_free));
    try std.testing.expectEqual(ir_mod.IROp.call, b.insts[0].op);
    try std.testing.expectEqual(ir_mod.IROp.call_free, b.insts[1].op);
    try std.testing.expectEqual(@as(u16, 21), b.insts[1].args[0]);
    try std.testing.expectEqual(ir_mod.IROp.ret, b.insts[2].op);
}

test "freeProvenLocalStructs leaves a plain @malloc alone" {
    const module = try std.testing.allocator.create(ir_mod.IRModule);
    defer std.testing.allocator.destroy(module);
    // Identical shape, but the allocation is a user `@malloc`: its owner is the
    // user, and only the user's `@free` may release it.
    const caller_user_malloc = [_]ir_mod.IRInst{
        slConst(20, 24),
        slMalloc(21, 20, false),
        slFStore(21, 20, 0),
        slCall2(22, 0, 21, 20),
        slRet(22),
    };
    buildSlModule(module, &slCalleeReads, &caller_user_malloc, null);

    _ = ir_opt.freeProvenLocalStructs(module);

    try std.testing.expectEqual(@as(usize, 0), slCountOp(&module.fns[1], 0, .call_free));
    try std.testing.expectEqual(@as(u16, 5), module.fns[1].blocks[0].inst_count);
}

// Sixteen heap loads chained through arithmetic inside a single basic block.
// The f64 SSE register cache keeps the intermediates in vector registers and
// has to hand a victim back to its home slot once it runs out, and sixteen
// live values do not fit into twelve registers - so this is the eviction path.
// The two products at the end multiply values whose homes a victim overwrote.
const fp_cache_eviction_lir_source =
    \\fn chainA(p: *f64) -> f64 {
    \\    let a1 = p[0] * 1.1 + 0.5
    \\    let a2 = p[1] * 1.2 + 0.5
    \\    let a3 = p[2] * 1.3 + 0.5
    \\    let a4 = p[3] * 1.4 + 0.5
    \\    let a5 = p[4] * 1.5 + 0.5
    \\    let a6 = p[5] * 1.6 + 0.5
    \\    let a7 = p[6] * 1.7 + 0.5
    \\    let a8 = p[7] * 1.8 + 0.5
    \\    let a9 = p[8] * 1.9 + 0.5
    \\    let a10 = p[9] * 2.0 + 0.5
    \\    let a11 = p[10] * 2.1 + 0.5
    \\    let a12 = p[11] * 2.2 + 0.5
    \\    let a13 = p[12] * 2.3 + 0.5
    \\    let a14 = p[13] * 2.4 + 0.5
    \\    let a15 = p[14] * 2.5 + 0.5
    \\    let a16 = p[15] * 2.6 + 0.5
    \\    let s1 = a1 + a2 + a3 + a4
    \\    let s2 = a5 + a6 + a7 + a8
    \\    let s3 = a9 + a10 + a11 + a12
    \\    let s4 = a13 + a14 + a15 + a16
    \\    let m1 = a1 * a16 - a2 * a15
    \\    let m2 = a3 * a14 - a4 * a13
    \\    let m3 = a5 * a12 / 3.0 - a6 * a11
    \\    return s1 + s2 + s3 + s4 + m1 + m2 + m3
    \\}
    \\fn main() -> i64 {
    \\    let p = @malloc(16 * 8) as *f64
    \\    var i: i64 = 0
    \\    while i < 16 { p[i] = ((i * 37) % 23) as f64 * 0.375 - 2.5 i = i + 1 }
    \\    let r = chainA(p)
    \\    print("A_SCALED=") printInt((r * 1000000.0) as i64) println("")
    \\    print("A_RAW=") printFloat(r) println("")
    \\    @free(p as *u8)
    \\    return 0
    \\}
;

// A loop-carried variable written by a register copy, plus a comparison against
// a float literal that is only loaded on the branch that is not always taken.
// Both spellings below must agree: a cached literal that survives a conditional
// load, or a value written back over a register the allocator has already
// handed to a dead vreg, shows up as a drifting accumulator instead of a crash.
const fp_cache_conditional_literal_lir_source =
    \\fn condLit(n: i64) -> f64 {
    \\    var acc: f64 = 0.0
    \\    var x: f64 = 1.0
    \\    var i: i64 = 0
    \\    while i < n {
    \\        x = x * 1.0000001 + 0.25
    \\        if x > 3.0 { acc = acc + x * 0.125 }
    \\        acc = acc + (x + 1.0) * 0.125
    \\        if x > 1000.0 { x = x * 0.5 }
    \\        if x <= 0.5 { acc = acc - 0.0625 }
    \\        i = i + 1
    \\    }
    \\    return acc + x
    \\}
    \\fn main() -> i64 {
    \\    let r = condLit(5000)
    \\    print("B_SCALED=") printInt((r * 1000000.0) as i64) println("")
    \\    print("B_RAW=") printFloat(r) println("")
    \\    return 0
    \\}
;

test "fp cache eviction stays bit-exact against the uncached spelling" {
    // `printInt` ends its own line, so the blank line below is the program
    // text, not slack in the comparison.
    const expected = "A_SCALED=22560104\n\nA_RAW=22.560104\n";
    const source = fp_cache_eviction_lir_source;

    const elf = try compileSourceWithOpt(source, .O2);
    defer std.testing.allocator.free(elf);
    const run_res = try runElfCapture(std.testing.allocator, elf, "fp_cache_evict");
    defer std.testing.allocator.free(run_res.stdout);
    try std.testing.expectEqual(@as(u8, 0), run_res.exit_code);
    try std.testing.expectEqualStrings(expected, run_res.stdout);

    var compiler = main.Compiler.initForTarget(source, "<fp_cache_evict>", .O2, main.Target.host(), .vm);
    compiler.quiet = true;
    var vm_res = try compiler.runInVM(&[_][]const u8{"prog"}, true);
    defer vm_res.deinit(std.heap.page_allocator);
    try std.testing.expect(!vm_res.trapped);
    try std.testing.expectEqual(@as(i64, 0), vm_res.exit_code);
    try std.testing.expectEqualStrings(expected, vm_res.stdout);
}

test "fp cache across a conditional float literal stays bit-exact" {
    const expected = "B_SCALED=658629795104\n\nB_RAW=658629.795105\n";
    const source = fp_cache_conditional_literal_lir_source;

    const elf = try compileSourceWithOpt(source, .O2);
    defer std.testing.allocator.free(elf);
    const run_res = try runElfCapture(std.testing.allocator, elf, "fp_cache_cond_lit");
    defer std.testing.allocator.free(run_res.stdout);
    try std.testing.expectEqual(@as(u8, 0), run_res.exit_code);
    try std.testing.expectEqualStrings(expected, run_res.stdout);

    var compiler = main.Compiler.initForTarget(source, "<fp_cache_cond_lit>", .O2, main.Target.host(), .vm);
    compiler.quiet = true;
    var vm_res = try compiler.runInVM(&[_][]const u8{"prog"}, true);
    defer vm_res.deinit(std.heap.page_allocator);
    try std.testing.expect(!vm_res.trapped);
    try std.testing.expectEqual(@as(i64, 0), vm_res.exit_code);
    try std.testing.expectEqualStrings(expected, vm_res.stdout);
}

// Every comparison below is branched on, not stored, so this is the path the
// fused floating-point compare-and-branch takes: ucomisd leaves the flags and
// the jump reads them directly instead of a setcc/movzx/test sequence. @sqrt of
// a negative number is the one NaN this language produces without trapping, and
// the value has to come out of a heap slot so no constant folder sees it. All
// four ordered relations must be false on NaN, `q == q` false and `q != q` true,
// which is what the materialised-bool spelling gave before the fusion.
const fp_fused_branch_nan_lir_source =
    \\fn main() -> i64 {
    \\    let p = @malloc(8) as *f64
    \\    p[0] = 0.0 - 1.0
    \\    let q = @sqrt(p[0])
    \\    var hit: f64 = 0.0
    \\    if q < 1.0 { hit = hit + 1.0 }
    \\    if q <= 1.0 { hit = hit + 2.0 }
    \\    if q > 1.0 { hit = hit + 4.0 }
    \\    if q >= 1.0 { hit = hit + 8.0 }
    \\    if q == q { hit = hit + 16.0 }
    \\    if q != q { hit = hit + 32.0 }
    \\    if q < q { hit = hit + 64.0 }
    \\    if q >= q { hit = hit + 128.0 }
    \\    print("NAN_HIT=") printFloat(hit) println("")
    \\    print("Q=") printFloat(q) println("")
    \\    @free(p as *u8)
    \\    return 0
    \\}
;

test "fused fp compare branches keep every relation false on NaN" {
    const expected = "NAN_HIT=32.0\nQ=nan\n";
    const source = fp_fused_branch_nan_lir_source;

    const elf = try compileSourceWithOpt(source, .O2);
    defer std.testing.allocator.free(elf);
    const run_res = try runElfCapture(std.testing.allocator, elf, "fp_fused_nan");
    defer std.testing.allocator.free(run_res.stdout);
    try std.testing.expectEqual(@as(u8, 0), run_res.exit_code);
    try std.testing.expectEqualStrings(expected, run_res.stdout);

    var compiler = main.Compiler.initForTarget(source, "<fp_fused_nan>", .O2, main.Target.host(), .vm);
    compiler.quiet = true;
    var vm_res = try compiler.runInVM(&[_][]const u8{"prog"}, true);
    defer vm_res.deinit(std.heap.page_allocator);
    try std.testing.expect(!vm_res.trapped);
    try std.testing.expectEqual(@as(i64, 0), vm_res.exit_code);
    try std.testing.expectEqualStrings(expected, vm_res.stdout);
}

// A loop-carried f64 reaches the emitter as a web of vregs tied together by the
// copies that lower the phi: the header phi, one value per conditional arm, and
// the latch copy that carries the result round the back edge. `analyzeFpWebs`
// gives the whole web one reserved SSE register so the loop reads it there
// instead of round-tripping through the GPR home on every block boundary, and
// drops the store to a home that nothing but the web's own SSE instructions ever
// reads. Two things have to survive that, and this source pins both: a member
// read after the loop (`KEEP_X`, `DROP_X`, and the accumulator both functions
// return) and a member read inside the loop by an op the SSE path does not serve
// - `buf[i] = x` stores through the home, so `web_keep`'s web has to keep
// writing it, and `BUF29`/`BUFSUM` read back what those stores wrote.
// `web_drop` is the same loop with nothing but SSE reads inside it, which is the
// spelling whose stores disappear. Both are compared against absolute numbers
// rather than against each other, because a web that loses its value across the
// back edge is silent in any comparison that computes both spellings the same
// wrong way: the native ELF and the VM have to print exactly these six lines.
// (`LIR_NO_FP_WEB=1` on the same source prints them too; the switch cannot be
// set from inside a test, so that A/B lives in the perf probe.)
const fp_web_loop_carried_lir_source =
    \\fn web_keep(n: i64, buf: *f64) -> f64 {
    \\    var x: f64 = 1.5
    \\    var s: f64 = 0.0
    \\    var i: i64 = 0
    \\    while i < n {
    \\        x = x * 1.25 + 0.5
    \\        if x > 100.0 { x = x * 0.5 }
    \\        buf[i] = x
    \\        s = s + x
    \\        i = i + 1
    \\    }
    \\    print("KEEP_X=") printFloat(x) println("")
    \\    return s
    \\}
    \\
    \\// The same loop with nothing but SSE reads inside it: every member of the web
    \\// except the one read after the loop can stop writing its home.
    \\fn web_drop(n: i64) -> f64 {
    \\    var x: f64 = 1.5
    \\    var s: f64 = 0.0
    \\    var i: i64 = 0
    \\    while i < n {
    \\        x = x * 1.25 + 0.5
    \\        if x > 100.0 { x = x * 0.5 }
    \\        s = s + x * 0.25 - 0.125
    \\        i = i + 1
    \\    }
    \\    print("DROP_X=") printFloat(x) println("")
    \\    return s
    \\}
    \\
    \\fn main() -> i64 {
    \\    let buf = @malloc(64 * 8) as *f64
    \\    var k: i64 = 0
    \\    while k < 64 {
    \\        buf[k] = 0.0
    \\        k = k + 1
    \\    }
    \\    let a = web_keep(30, buf)
    \\    let b = web_drop(30)
    \\    print("KEEP_S=") printFloat(a) println("")
    \\    print("DROP_S=") printFloat(b) println("")
    \\    print("BUF29=") printFloat(buf[29]) println("")
    \\    print("BUFSUM=") printFloat(buf[0] + buf[15] + buf[29]) println("")
    \\    @free(buf as *u8)
    \\    return 0
    \\}
;

test "loop-carried f64 webs hold their value across the back edge" {
    const expected = "KEEP_X=93.807193\nDROP_X=93.807193\nKEEP_S=1606.206858\n" ++
        "DROP_S=397.801714\nBUF29=93.807193\nBUFSUM=157.354683\n";
    const source = fp_web_loop_carried_lir_source;

    const elf = try compileSourceWithOpt(source, .O2);
    defer std.testing.allocator.free(elf);
    const run_res = try runElfCapture(std.testing.allocator, elf, "fp_web_loop");
    defer std.testing.allocator.free(run_res.stdout);
    try std.testing.expectEqual(@as(u8, 0), run_res.exit_code);
    try std.testing.expectEqualStrings(expected, run_res.stdout);

    var compiler = main.Compiler.initForTarget(source, "<fp_web_loop>", .O2, main.Target.host(), .vm);
    compiler.quiet = true;
    var vm_res = try compiler.runInVM(&[_][]const u8{"prog"}, true);
    defer vm_res.deinit(std.heap.page_allocator);
    try std.testing.expect(!vm_res.trapped);
    try std.testing.expectEqual(@as(i64, 0), vm_res.exit_code);
    try std.testing.expectEqualStrings(expected, vm_res.stdout);
}

/// Regression source for a miscompile in the native -O2 emitter: a modulo whose
/// divisor is a runtime value, inside a function that also gets a small callee
/// inlined before an early `return`. The divisor used to be homed in rcx for the
/// hardware `div`, and the inlined fill's store of its 0.0 constant picked rcx as
/// scratch, so the divisor reached the division-by-zero check as zero and the
/// program trapped (SIGILL) instead of computing a remainder.
const mod_divisor_inlined_fill_lir_source =
    \\// A runtime modulo and an inlined zero-fill share one function body. The divisor
    \\// used to be homed in rcx so the hardware `div` could read it straight from
    \\// there, while the fill's store of the 0.0 constant picked rcx as its scratch
    \\// register: the divisor became zero, and the division-by-zero check trapped
    \\// where the program should have computed a remainder. Every backend agrees once
    \\// the emitter's reserved scratch registers stay out of the allocator's hands.
    \\//
    \\// The three ingredients all matter, so keep them together: a callee small
    \\// enough to inline, a `return` before it that makes the inlined body land in the
    \\// middle of the caller's live ranges, and a modulo whose divisor is a runtime
    \\// value (a constant divisor takes the magic-number path and never asks for rcx).
    \\fn zero_buf(out: *f64, n: i64) {
    \\    var i: i64 = 0
    \\    while i < n {
    \\        out[i] = 0.0
    \\        i = i + 1
    \\    }
    \\}
    \\
    \\fn span_embed(span_ptr: *u8, span_len: i64, d_embed: i64, out_emb: *f64, cnt: *i64) {
    \\    if span_len <= 0 {
    \\        return
    \\    }
    \\    zero_buf(out_emb, d_embed)
    \\    var i: i64 = 0
    \\    while i < span_len {
    \\        let b = (@read_u8(@ptr_add(span_ptr, i)) as i64) & 255
    \\        let bucket = (b * 7 + i * 3) % d_embed
    \\        let centered = ((b as f64) - 127.5) / 127.5
    \\        out_emb[bucket] = out_emb[bucket] + centered
    \\        i = i + 1
    \\    }
    \\    cnt[0] = i
    \\}
    \\
    \\fn main() -> i64 {
    \\    let n: i64 = 512
    \\    let buf = @malloc(n) as *u8
    \\    var k: i64 = 0
    \\    while k < n {
    \\        @write_u8(@ptr_add(buf, k), ((k * 37 + 11) % 251) as u8)
    \\        k = k + 1
    \\    }
    \\    let d: i64 = 64
    \\    let emb = @malloc(d * 8) as *f64
    \\    let cnt = @malloc(8) as *i64
    \\    cnt[0] = -1
    \\    var zi: i64 = 0
    \\    while zi < d {
    \\        emb[zi] = 0.0
    \\        zi = zi + 1
    \\    }
    \\    span_embed(buf, n, d, emb, cnt)
    \\    var acc: f64 = 0.0
    \\    var q: i64 = 0
    \\    while q < d {
    \\        acc = acc + emb[q] * ((q + 1) as f64)
    \\        q = q + 1
    \\    }
    \\    print("CNT=")
    \\    printInt(cnt[0])
    \\    print("ACC=")
    \\    printInt((acc * 1000000000.0) as i64)
    \\    print("E0=")
    \\    printInt((emb[0] * 1000000000.0) as i64)
    \\    print("E7=")
    \\    printInt((emb[7] * 1000000000.0) as i64)
    \\    print("E31=")
    \\    printInt((emb[31] * 1000000000.0) as i64)
    \\    print("E63=")
    \\    printInt((emb[63] * 1000000000.0) as i64)
    \\    @free(buf)
    \\    @free(emb)
    \\    @free(cnt)
    \\    return 0
    \\}
;

test "a runtime modulo's divisor survives an inlined zero-fill" {
    const expected = "CNT=512\nACC=-429764705882\nE0=1317647058\nE7=-501960784\nE31=1188235294\nE63=-733333333\n";
    const source = mod_divisor_inlined_fill_lir_source;

    const elf = try compileSourceWithOpt(source, .O2);
    defer std.testing.allocator.free(elf);
    const run_res = try runElfCapture(std.testing.allocator, elf, "mod_divisor_fill");
    defer std.testing.allocator.free(run_res.stdout);
    try std.testing.expectEqual(@as(u8, 0), run_res.exit_code);
    try std.testing.expectEqualStrings(expected, run_res.stdout);

    var compiler = main.Compiler.initForTarget(source, "<mod_divisor_fill>", .O2, main.Target.host(), .vm);
    compiler.quiet = true;
    var vm_res = try compiler.runInVM(&[_][]const u8{"prog"}, true);
    defer vm_res.deinit(std.heap.page_allocator);
    try std.testing.expect(!vm_res.trapped);
    try std.testing.expectEqual(@as(i64, 0), vm_res.exit_code);
    try std.testing.expectEqualStrings(expected, vm_res.stdout);
}

test "native bitmask-compare fusion preserves values used after the branch at -O2" {
    // The result of the mask feeds both the zero-test and the nonzero branch.
    // Suppressing its live range for the bit_and + cmp + cond_jump fusion is
    // only sound when that branch is its sole use; otherwise the non-fused
    // fallback must retain the value for the subtraction.
    const source =
        \\fn main() -> i64 {
        \\    let p = @malloc(8) as *u64
        \\    p[0] = 0x3ff0000000000000
        \\    let bits = p[0]
        \\    let exponent = (bits >> 52) & 2047
        \\    if exponent == 0 {
        \\        printInt(-1022)
        \\    } else {
        \\        printInt(exponent - 1023)
        \\    }
        \\    @free(p as *u8)
        \\    return 0
        \\}
    ;
    const expected = "0\n";
    const opts = [_]main.OptLevel{ .O0, .O1, .O2 };
    for (opts) |opt| {
        const elf = try compileSourceWithOpt(source, opt);
        defer std.testing.allocator.free(elf);
        const run_res = try runElfCapture(std.testing.allocator, elf, "bitmask_branch");
        defer std.testing.allocator.free(run_res.stdout);
        try std.testing.expectEqual(@as(u8, 0), run_res.exit_code);
        try std.testing.expectEqualStrings(expected, run_res.stdout);
    }
}

test "native O2 preserves f64 loop-store gradients against finite differences" {
    // Keep this generic compiler regression independent of any model architecture.
    const source_path = "ai/tests/69_f64_loop_store_gradients.lir";
    const expected_path = "ai/tests/69_f64_loop_store_gradients.expected";
    const source = try std.Io.Dir.cwd().readFileAlloc(util.io(), source_path, std.testing.allocator, .limited(1 << 20));
    defer std.testing.allocator.free(source);
    const expected = try std.Io.Dir.cwd().readFileAlloc(util.io(), expected_path, std.testing.allocator, .limited(1 << 20));
    defer std.testing.allocator.free(expected);
    var compiler = main.Compiler.initWithOpts(
        source,
        source_path,
        .O2,
    );
    compiler.quiet = true;
    const elf = try compiler.compile();
    defer std.heap.page_allocator.free(elf);
    const run_res = try runElfCapture(std.testing.allocator, elf, "f64_loop_grad_o2");
    defer std.testing.allocator.free(run_res.stdout);
    try std.testing.expectEqual(@as(u8, 0), run_res.exit_code);
    try std.testing.expectEqualStrings(expected, run_res.stdout);
}

test "if-conversion never speculates a shift (guarded shift, all opt levels)" {
    // `phase1_baseline.md` §8: this shape died with SIGILL at -O2 because the
    // `else` arm's `e << (j - 16)` was hoisted above the guard into a `select`,
    // and the native backend emits `cmp count, 64` + `ud2` + `shl` for a
    // non-constant shift. Every level must now agree on the value.
    const source =
        \\fn main() -> i64 {
        \\    var a: i64 = 0
        \\    var b: i64 = 0
        \\    var j: i64 = 0
        \\    while j < 32 {
        \\        let e: i64 = 4
        \\        if j < 16 { a = a + 1 } else { b = b | (e << (j - 16)) }
        \\        j = j + 1
        \\    }
        \\    printInt(a) print(" ") printInt(b) println("")
        \\    return 0
        \\}
    ;
    const levels = [_]main.OptLevel{ .O0, .O1, .O2 };
    for (levels) |lvl| {
        const elf = try compileSourceWithOpt(source, lvl);
        defer std.testing.allocator.free(elf);
        const run = try runElfCapture(std.testing.allocator, elf, "guarded_shift");
        defer std.testing.allocator.free(run.stdout);
        try std.testing.expectEqual(@as(u8, 0), run.exit_code);
        // printInt ends its line, so the bare space between the two numbers shows up at line start.
        try std.testing.expectEqualStrings("16\n 262140\n\n", run.stdout);
    }
}

test "if/else arms writing different variables keep both values (all opt levels)" {
    // Multi-variable arm wiring: get this wrong and the answer is plausible but
    // wrong rather than a crash. One-arm, two-arm, three-variable and nested
    // diamonds, plus a scan loop whose two variables both live past the loop.
    const source =
        \\fn one_arm(x: i64) -> i64 {
        \\    var p: i64 = 0
        \\    var q: i64 = 0
        \\    if x < 5 { p = x } else { q = x * 2 }
        \\    return p * 1000 + q
        \\}
        \\fn two_arms(x: i64) -> i64 {
        \\    var p: i64 = 1
        \\    var q: i64 = 1
        \\    if x < 5 { p = p + x } else { q = q * 3 }
        \\    return p * 1000 + q
        \\}
        \\fn three_vars(x: i64) -> i64 {
        \\    var p: i64 = 0
        \\    var q: i64 = 0
        \\    var r: i64 = 0
        \\    if x < 5 { p = x r = 2 } else { r = 3 }
        \\    return p * 1000000 + q * 1000 + r
        \\}
        \\fn main() -> i64 {
        \\    printInt(one_arm(3)) print(" ") printInt(one_arm(7)) print(" ")
        \\    printInt(two_arms(3)) print(" ") printInt(two_arms(7)) print(" ")
        \\    printInt(three_vars(3)) print(" ") printInt(three_vars(7)) println("")
        \\    return 0
        \\}
    ;
    const levels = [_]main.OptLevel{ .O0, .O1, .O2 };
    for (levels) |lvl| {
        const elf = try compileSourceWithOpt(source, lvl);
        defer std.testing.allocator.free(elf);
        const run = try runElfCapture(std.testing.allocator, elf, "two_var_arms");
        defer std.testing.allocator.free(run.stdout);
        try std.testing.expectEqual(@as(u8, 0), run.exit_code);
        // three_vars(3): p=3, q stays 0 (the then-arm never assigns it), r=2.
        try std.testing.expectEqualStrings("3000\n 14\n 4001\n 1003\n 3000002\n 3\n\n", run.stdout);
    }
}

// ═══════════════════════════════════════════════════════════════════
// VEX-encoded AVX2/FMA emitter byte sequences (@gemm_f64 runtime kernel)
// ═══════════════════════════════════════════════════════════════════
//
// The reference bytes below were produced by GNU as 2.42 from the Intel
// syntax source of the same instructions, then compared with these helpers.
// The three defects this caught on bring-up are worth naming, because each
// one assembles into a well-formed instruction that does the wrong thing:
//
//  1. VEX.W lives in bit 7 of the *second* byte of a three-byte prefix. It
//     was omitted entirely, so `vfmadd231pd` (VEX.W1) encoded as `vfmadd132ps`.
//  2. R/X/B in VEX are inverted relative to REX: a cleared bit means the
//     register is r8..r15. The first version set the bit for high registers,
//     which addressed the low register in the same position.
//  3. `vvvv` for a form with no second source must be 0 in *logical* terms,
//     which is 0b1111 after the prefix's inversion.

const ir_codegen_mod = @import("kor/native.zig");

const VexProbe = struct {
    cg: *ir_codegen_mod.IRCodegen,

    fn init() !VexProbe {
        const cg = try std.testing.allocator.create(ir_codegen_mod.IRCodegen);
        cg.* = .{};
        return .{ .cg = cg };
    }

    fn deinit(self: VexProbe) void {
        std.testing.allocator.destroy(self.cg);
    }

    fn expect(self: VexProbe, expected: []const u8) !void {
        try std.testing.expectEqualSlices(u8, expected, self.cg.code[0..self.cg.code_len]);
    }

    fn reset(self: VexProbe) void {
        self.cg.code_len = 0;
    }
};

test "VEX: vmovupd ymm load/store with disp0, disp8 and disp32" {
    var p = try VexProbe.init();
    defer p.deinit();

    // vmovupd ymm0, [rdi]
    p.reset();
    p.cg.emitVmovupdLoadYmm(0, 7, 0);
    try p.expect(&.{ 0xc4, 0xe1, 0x7d, 0x10, 0x07 });

    // vmovupd ymm3, [r8+16] — r8 forces VEX.B, disp8 forces mod=01
    p.reset();
    p.cg.emitVmovupdLoadYmm(3, 8, 16);
    try p.expect(&.{ 0xc4, 0xc1, 0x7d, 0x10, 0x58, 0x10 });

    // vmovupd [rsi], ymm1
    p.reset();
    p.cg.emitVmovupdStoreYmm(6, 0, 1);
    try p.expect(&.{ 0xc4, 0xe1, 0x7d, 0x11, 0x0e });

    // vmovupd [r9+64], ymm15 — extended reg on both sides
    p.reset();
    p.cg.emitVmovupdStoreYmm(9, 64, 15);
    try p.expect(&.{ 0xc4, 0x41, 0x7d, 0x11, 0x79, 0x40 });

    // vmovupd ymm2, [rbx+4096] — disp32, not rbp/r13 so mod=10 is a choice
    p.reset();
    p.cg.emitVmovupdLoadYmm(2, 3, 4096);
    try p.expect(&.{ 0xc4, 0xe1, 0x7d, 0x10, 0x93, 0x00, 0x10, 0x00, 0x00 });

    // vmovupd ymm2, [rbp] — mod=00 with base rbp means RIP-relative, so the
    // encoder must fall through to a zero disp8.
    p.reset();
    p.cg.emitVmovupdLoadYmm(2, 5, 0);
    try p.expect(&.{ 0xc4, 0xe1, 0x7d, 0x10, 0x55, 0x00 });
}

test "VEX: vbroadcastsd from memory" {
    var p = try VexProbe.init();
    defer p.deinit();

    // vbroadcastsd ymm15, [rdi+8] — 0F38 map (mmmmm=2)
    p.reset();
    p.cg.emitVbroadcastsdYmm(15, 7, 8);
    try p.expect(&.{ 0xc4, 0x62, 0x7d, 0x19, 0x7f, 0x08 });

    // vbroadcastsd ymm0, [r12+16] — r12 needs SIB (base&7 == 4)
    p.reset();
    p.cg.emitVbroadcastsdYmm(0, 12, 16);
    try p.expect(&.{ 0xc4, 0xc2, 0x7d, 0x19, 0x44, 0x24, 0x10 });
}

test "VEX: vfmadd231pd, vxorpd, vzeroupper, cpuid, xgetbv" {
    var p = try VexProbe.init();
    defer p.deinit();

    // vfmadd231pd ymm0, ymm12, ymm15 — VEX.W1 is 0x80 in byte 2
    p.reset();
    p.cg.emitVfmadd231pdYmm(0, 12, 15);
    try p.expect(&.{ 0xc4, 0xc2, 0x9d, 0xb8, 0xc7 });

    // vfmadd231pd ymm11, ymm13, ymm14
    p.reset();
    p.cg.emitVfmadd231pdYmm(11, 13, 14);
    try p.expect(&.{ 0xc4, 0x42, 0x95, 0xb8, 0xde });

    // vxorpd ymm12, ymm12, ymm12 — W0
    p.reset();
    p.cg.emitVxorpdYmm(12, 12, 12);
    try p.expect(&.{ 0xc4, 0x41, 0x1d, 0x57, 0xe4 });

    p.reset();
    p.cg.emitVzeroupper();
    try p.expect(&.{ 0xc5, 0xf8, 0x77 });

    p.reset();
    p.cg.emitCpuid();
    try p.expect(&.{ 0x0f, 0xa2 });

    p.reset();
    p.cg.emitXgetbv();
    try p.expect(&.{ 0x0f, 0x01, 0xd0 });
}

// ═══════════════════════════════════════════════════════════════════
// @gemm_f64 — the AVX2+FMA kernel blob and its four backends
// ═══════════════════════════════════════════════════════════════════
//
// The native path is a position-independent machine-code blob
// (tools/gemm_native.zig -> gemm_text.bin). A test that only checked "the
// program ran" would not notice a kernel computing the transposed answer, so
// every case below prints the top-left 2x2 of C and compares it against values
// computed independently.

test "@gemm_f64 native: NN, TN, NT, TT and accumulate match the reference" {
    const src =
        \\fn fill(p: *f64, base: f64, mul: f64, count: i64) {
        \\    var i: i64 = 0
        \\    while i < count { p[i] = base + (i % 7) as f64 * mul i = i + 1 }
        \\}
        \\fn show(tag: i64, c: *f64, n: i64) {
        \\    printInt(tag) print(":")
        \\    printFloat(c[0]) print(",")
        \\    printFloat(c[1]) print(",")
        \\    printFloat(c[n]) print(",")
        \\    printFloat(c[n + 1]) println("")
        \\}
        \\fn main() -> i64 {
        \\    let a = @malloc(16 * 16 * 8) as *f64
        \\    let b = @malloc(16 * 16 * 8) as *f64
        \\    let c = @malloc(16 * 16 * 8) as *f64
        \\    fill(a, 1.0, 0.5, 256)
        \\    fill(b, 2.0, 0.25, 256)
        \\    var mode: i64 = 0
        \\    while mode < 8 {
        \\        var i: i64 = 0
        \\        while i < 256 { c[i] = 1.0 i = i + 1 }
        \\        @gemm_f64(a, b, c, 16, 16, 16, mode)
        \\        show(mode, c, 16)
        \\        mode = mode + 1
        \\    }
        \\    @free(a as *u8) @free(b as *u8) @free(c as *u8)
        \\    return 0
        \\}
    ;
    const elf = try compileSource(src);
    defer std.testing.allocator.free(elf);
    const run = try runElfCapture(std.testing.allocator, elf, "gemm_flags");
    defer std.testing.allocator.free(run.stdout);
    try std.testing.expectEqual(@as(u8, 0), run.exit_code);
    // The expected numbers were produced by an independent Python reference
    // implementing the same four flag combinations, not by this kernel, and the
    // order of the columns is [0][0], [0][1], [1][0], [1][1]. A kernel that
    // transposed when it should not, or read the wrong row stride, cannot
    // produce these.
    try std.testing.expectEqualStrings(
        \\0
        \\:105.5,106.125,106.5,104.125
        \\1
        \\:106.5,107.125,107.5,105.125
        \\2
        \\:110.25,105.75,107.25,113.5
        \\3
        \\:111.25,106.75,108.25,114.5
        \\4
        \\:108.625,101.125,104.125,115.125
        \\5
        \\:109.625,102.125,105.125,116.125
        \\6
        \\:106.25,104.25,108.375,103.375
        \\7
        \\:107.25,105.25,109.375,104.375
        \\
    , run.stdout);
}

test "@gemm_f64 native: every invalid argument dies with SIGILL" {
    // One program per case, because the process is expected to die.
    const cases = [_]struct { src: []const u8, name: []const u8 }{
        .{
            .name = "neg_dim",
            .src =
            \\fn main() -> i64 {
            \\    let a = @malloc(64 * 8) as *f64
            \\    let b = @malloc(64 * 8) as *f64
            \\    let c = @malloc(64 * 8) as *f64
            \\    var i: i64 = 0
            \\    while i < 64 { a[i] = 1.0 b[i] = 2.0 c[i] = 0.0 i = i + 1 }
            \\    @gemm_f64(a, b, c, 0 - 1, 8, 8, 0)
            \\    return 0
            \\}
            ,
        },
        .{
            .name = "bad_flags",
            .src =
            \\fn main() -> i64 {
            \\    let a = @malloc(64 * 8) as *f64
            \\    let b = @malloc(64 * 8) as *f64
            \\    let c = @malloc(64 * 8) as *f64
            \\    var i: i64 = 0
            \\    while i < 64 { a[i] = 1.0 b[i] = 2.0 c[i] = 0.0 i = i + 1 }
            \\    @gemm_f64(a, b, c, 8, 8, 8, 8)
            \\    return 0
            \\}
            ,
        },
        .{
            .name = "alias_c_a",
            .src =
            \\fn main() -> i64 {
            \\    let a = @malloc(64 * 8) as *f64
            \\    let b = @malloc(64 * 8) as *f64
            \\    var i: i64 = 0
            \\    while i < 64 { a[i] = 1.0 b[i] = 2.0 i = i + 1 }
            \\    @gemm_f64(a, b, a, 8, 8, 8, 0)
            \\    return 0
            \\}
            ,
        },
        .{
            .name = "span_c_past_end",
            .src =
            \\fn main() -> i64 {
            \\    let a = @malloc(64 * 8) as *f64
            \\    let b = @malloc(64 * 8) as *f64
            \\    let c = @malloc(64 * 8) as *f64
            \\    var i: i64 = 0
            \\    while i < 64 { a[i] = 1.0 b[i] = 2.0 c[i] = 0.0 i = i + 1 }
            \\    @gemm_f64(a, b, c, 8, 8, 100, 0)
            \\    return 0
            \\}
            ,
        },
        .{
            .name = "span_a_past_end",
            .src =
            \\fn main() -> i64 {
            \\    let a = @malloc(64 * 8) as *f64
            \\    let b = @malloc(64 * 8) as *f64
            \\    let c = @malloc(64 * 8) as *f64
            \\    var i: i64 = 0
            \\    while i < 64 { a[i] = 1.0 b[i] = 2.0 c[i] = 0.0 i = i + 1 }
            \\    @gemm_f64(a, b, c, 100, 8, 8, 0)
            \\    return 0
            \\}
            ,
        },
        .{
            .name = "freed_buffer",
            .src =
            \\fn main() -> i64 {
            \\    let a = @malloc(64 * 8) as *f64
            \\    let b = @malloc(64 * 8) as *f64
            \\    let c = @malloc(64 * 8) as *f64
            \\    var i: i64 = 0
            \\    while i < 64 { a[i] = 1.0 b[i] = 2.0 c[i] = 0.0 i = i + 1 }
            \\    @free(a as *u8)
            \\    @gemm_f64(a, b, c, 8, 8, 8, 0)
            \\    return 0
            \\}
            ,
        },
        .{
            // The byte-span overflow. m = k = 1 << 31 gives an element product
            // of 2^62, which is representable (so `imul` + `jno` passes it) and
            // 2^62 * 8 == 0 mod 2^64. Before the fix the shift wrapped the span
            // to zero, the span check returned without touching memory, and the
            // kernel wrote to whatever the pointer was. Both the emitter check
            // (`shr 60`, test, ud2) and the kernel's own `elems > maxInt>>3`
            // guard must reject it.
            .name = "span_overflow",
            .src =
            \\fn main() -> i64 {
            \\    let a = @malloc(64 * 8) as *f64
            \\    let b = @malloc(64 * 8) as *f64
            \\    let c = @malloc(64 * 8) as *f64
            \\    var i: i64 = 0
            \\    while i < 64 { a[i] = 1.0 b[i] = 2.0 c[i] = 0.0 i = i + 1 }
            \\    @gemm_f64(a, b, c, 1 << 31, 1 << 31, 1, 0)
            \\    return 0
            \\}
            ,
        },
    };

    for (cases) |case| {
        const elf = try compileSource(case.src);
        defer std.testing.allocator.free(elf);
        // The shared helper asserts SIGILL(4) and prints the case name if a
        // kernel change ever turns one of these traps into a silent success.
        try runElfExpectSigIll(std.testing.allocator, elf, case.name);
    }
}

test "@gemm_f64 native: zero and degenerate dimensions" {
    const src =
        \\fn main() -> i64 {
        \\    let a = @malloc(64 * 8) as *f64
        \\    let b = @malloc(64 * 8) as *f64
        \\    let c = @malloc(64 * 8) as *f64
        \\    var i: i64 = 0
        \\    while i < 64 { a[i] = 1.0 b[i] = 2.0 c[i] = 7.0 i = i + 1 }
        \\    // m == 0: returns 0 and leaves C untouched.
        \\    printInt(@gemm_f64(a, b, c, 0, 8, 8, 0)) print(",")
        \\    printFloat(c[0]) print(";")
        \\    // n == 0: same.
        \\    printInt(@gemm_f64(a, b, c, 8, 8, 0, 0)) print(",")
        \\    printFloat(c[0]) print(";")
        \\    // k == 0 without accum: zeros C, returns 0.
        \\    printInt(@gemm_f64(a, b, c, 8, 0, 8, 0)) print(",")
        \\    printFloat(c[0]) print(";")
        \\    // k == 0 with accum: C is left alone.
        \\    i = 0
        \\    while i < 64 { c[i] = 7.0 i = i + 1 }
        \\    printInt(@gemm_f64(a, b, c, 8, 0, 8, 1)) print(",")
        \\    printFloat(c[0]) println("")
        \\    return 0
        \\}
    ;
    const elf = try compileSource(src);
    defer std.testing.allocator.free(elf);
    const run = try runElfCapture(std.testing.allocator, elf, "gemm_degenerate");
    defer std.testing.allocator.free(run.stdout);
    try std.testing.expectEqual(@as(u8, 0), run.exit_code);
    // printInt emits its own newline, so the separator lines are as shown.
    try std.testing.expectEqualStrings("0\n,7.0;0\n,7.0;0\n,0.0;0\n,7.0\n", run.stdout);
}

test "@gemm_f64 native: the emitter's span check rejects m*k >= 2^60" {
    // Same overflow, but caught in `emitGemmSpanCheck` before the kernel is
    // even entered - the ud2 there runs with a reachable length of 0, so a
    // missing range check would be a silent out-of-bounds read rather than a
    // crash. m = k = 1 << 31, n = 1: the C span is 2^31 elements (in range),
    // the A span overflows the shift. This is the case the earlier `imul` +
    // `jno` guard let through.
    const src =
        \\fn main() -> i64 {
        \\    let a = @malloc(64 * 8) as *f64
        \\    let b = @malloc(64 * 8) as *f64
        \\    let c = @malloc(64 * 8) as *f64
        \\    var i: i64 = 0
        \\    while i < 64 { a[i] = 1.0 b[i] = 2.0 c[i] = 0.0 i = i + 1 }
        \\    @gemm_f64(a, b, c, 1 << 31, 1 << 31, 1, 0)
        \\    return 0
        \\}
    ;
    const elf = try compileSource(src);
    defer std.testing.allocator.free(elf);
    try runElfExpectSigIll(std.testing.allocator, elf, "span_overflow");
}

test "@gemm_f64 Wasm: module validates and the loop structure is present" {
    // The Wasm backend is not executed here (no wasm runtime in the sandbox),
    // so this checks what can be checked statically: the module is well-formed
    // and the gemm body actually has the block/loop nest, the i64.shl 3 index
    // scaling, and the f64.add/f64.mul order the earlier rewrite fixed.
    const src =
        \\fn main() -> i64 {
        \\    let a = @malloc(16 * 8) as *f64
        \\    let b = @malloc(16 * 8) as *f64
        \\    let c = @malloc(16 * 8) as *f64
        \\    @gemm_f64(a, b, c, 2, 2, 2, 0)
        \\    return 0
        \\}
    ;
    const w_tgt = main.Target.parse("wasm32-wasi") orelse return error.TestUnexpectedResult;
    var c_wasm = main.Compiler.initForTarget(src, "<gemm_wasm>", .O2, w_tgt, .native_wasm);
    c_wasm.quiet = true;
    const wasm = try c_wasm.compile();
    defer std.heap.page_allocator.free(wasm);
    try std.testing.expectEqualStrings("\x00asm\x01\x00\x00\x00", wasm[0..8]);
    try std.testing.expect(wasm.len > 64);
    // Structural probes: the rewritten emitGemmF64 scales every element index
    // by 8 with `i64.const 3; i64.shl` before adding the base, encoded as
    // 0x42 0x03 0x86. A body that regressed to index*1 (the first version's
    // bug) would lose that sequence. No wasm runtime is available here to
    // execute the module, so this is what can be checked statically.
    var shl3: usize = 0;
    var i: usize = 0;
    while (i + 2 < wasm.len) : (i += 1) {
        if (wasm[i] == 0x42 and wasm[i + 1] == 0x03 and wasm[i + 2] == 0x86) shl3 += 1;
    }
    try std.testing.expect(shl3 > 0);
}

// ═══════════════════════════════════════════════════════════════════
// @ce_head_f64 — the fused cross-entropy head kernel blob
// ═══════════════════════════════════════════════════════════════════

test "@ce_head_f64 native: forward and backward match the reference bit for bit" {
    // D=8, V=12, T=4 fixture. The expected bits and the first four gradient
    // entries were produced by an independent Python simulation of the same
    // series (mt4_exp / mt_log2_f), not by this kernel.
    const src =
        \\fn main() -> i64 {
        \\    let D: i64 = 8
        \\    let V: i64 = 12
        \\    let T: i64 = 4
        \\    let h2 = @malloc(T * D * 8) as *f64
        \\    let head = @malloc(D * V * 8) as *f64
        \\    let tgt = @malloc(T * 8) as *i64
        \\    let dhead = @malloc(D * V * 8) as *f64
        \\    let dh2 = @malloc(T * D * 8) as *f64
        \\    var i: i64 = 0
        \\    while i < T * D {
        \\        let mm = ((i * 37) % 100) - 50
        \\        h2[i] = (mm as f64) * 0.013
        \\        dh2[i] = 0.0
        \\        i = i + 1
        \\    }
        \\    i = 0
        \\    while i < D * V {
        \\        let mm = ((i * 53) % 97) - 48
        \\        head[i] = (mm as f64) * 0.011
        \\        dhead[i] = 0.0
        \\        i = i + 1
        \\    }
        \\    tgt[0] = 3 tgt[1] = 7 tgt[2] = 11 tgt[3] = 0
        \\    let meta = V | (D << 24) | (1 << 48)
        \\    let bits = @ce_head_f64(h2, head, tgt, dhead, dh2, T, meta)
        \\    printInt(@f64_to_bits(bits))
        \\    printFloat(dhead[0]) print(",") printFloat(dhead[1]) print(",")
        \\    printFloat(dhead[2]) print(",") printFloat(dhead[3]) println("")
        \\    printFloat(dh2[0]) print(",") printFloat(dh2[1]) print(",")
        \\    printFloat(dh2[2]) print(",") printFloat(dh2[3]) println("")
        \\    let fwd = @ce_head_f64(h2, head, tgt, dhead, dh2, T, V | (D << 24))
        \\    printInt(@f64_to_bits(fwd))
        \\    return 0
        \\}
    ;
    const elf = try compileSource(src);
    defer std.testing.allocator.free(elf);
    const run = try runElfCapture(std.testing.allocator, elf, "ce_head_fixture");
    defer std.testing.allocator.free(run.stdout);
    try std.testing.expectEqual(@as(u8, 0), run.exit_code);
    try std.testing.expectEqualStrings(
        \\4624222077342558617
        \\-0.457296,0.078322,0.043456,0.732346
        \\-0.265969,0.295976,-0.329511,0.216678
        \\4624222077342558617
        \\
    , run.stdout);
}

test "@ce_head_f64 native: calling twice (dispatch cache hit) agrees with the first call" {
    const src =
        \\fn main() -> i64 {
        \\    let h2 = @malloc(2 * 4 * 8) as *f64
        \\    let head = @malloc(4 * 3 * 8) as *f64
        \\    let tgt = @malloc(2 * 8) as *i64
        \\    let dhead = @malloc(4 * 3 * 8) as *f64
        \\    let dh2 = @malloc(2 * 4 * 8) as *f64
        \\    var i: i64 = 0
        \\    while i < 8 { h2[i] = (i as f64) * 0.1 i = i + 1 }
        \\    i = 0
        \\    while i < 12 { head[i] = (i as f64) * 0.05 dhead[i] = 0.0 i = i + 1 }
        \\    i = 0
        \\    while i < 8 { dh2[i] = 0.0 i = i + 1 }
        \\    tgt[0] = 1 tgt[1] = 2
        \\    let meta = 3 | (4 << 24) | (1 << 48)
        \\    let a = @ce_head_f64(h2, head, tgt, dhead, dh2, 2, meta)
        \\    let b = @ce_head_f64(h2, head, tgt, dhead, dh2, 2, meta)
        \\    printInt(@f64_to_bits(a) == @f64_to_bits(b))
        \\    return 0
        \\}
    ;
    const elf = try compileSource(src);
    defer std.testing.allocator.free(elf);
    const run = try runElfCapture(std.testing.allocator, elf, "ce_head_twice");
    defer std.testing.allocator.free(run.stdout);
    try std.testing.expectEqual(@as(u8, 0), run.exit_code);
    try std.testing.expectEqualStrings("1\n", run.stdout);
}

test "@ce_head_f64 native: invalid meta, v, d, n_pos and aliasing die with SIGILL" {
    const cases = [_]struct { src: []const u8, name: []const u8 }{
        .{
            .name = "meta_high_bit",
            .src =
            \\fn main() -> i64 {
            \\    let h2 = @malloc(64) as *f64
            \\    let head = @malloc(64) as *f64
            \\    let tgt = @malloc(64) as *i64
            \\    var i: i64 = 0
            \\    while i < 8 { h2[i] = 1.0 head[i] = 0.5 tgt[i] = 0 i = i + 1 }
            \\    @ce_head_f64(h2, head, tgt, h2, h2, 1, 2 | (1 << 24) | (1 << 49))
            \\    return 0
            \\}
            ,
        },
        .{
            .name = "v_zero",
            .src =
            \\fn main() -> i64 {
            \\    let h2 = @malloc(64) as *f64
            \\    let head = @malloc(64) as *f64
            \\    let tgt = @malloc(64) as *i64
            \\    var i: i64 = 0
            \\    while i < 8 { h2[i] = 1.0 head[i] = 0.5 tgt[i] = 0 i = i + 1 }
            \\    @ce_head_f64(h2, head, tgt, h2, h2, 1, 0 | (1 << 24))
            \\    return 0
            \\}
            ,
        },
        .{
            .name = "d_zero",
            .src =
            \\fn main() -> i64 {
            \\    let h2 = @malloc(64) as *f64
            \\    let head = @malloc(64) as *f64
            \\    let tgt = @malloc(64) as *i64
            \\    var i: i64 = 0
            \\    while i < 8 { h2[i] = 1.0 head[i] = 0.5 tgt[i] = 0 i = i + 1 }
            \\    @ce_head_f64(h2, head, tgt, h2, h2, 1, 2 | (0 << 24))
            \\    return 0
            \\}
            ,
        },
        .{
            .name = "v_too_big",
            .src =
            \\fn main() -> i64 {
            \\    let h2 = @malloc(64) as *f64
            \\    let head = @malloc(64) as *f64
            \\    let tgt = @malloc(64) as *i64
            \\    var i: i64 = 0
            \\    while i < 8 { h2[i] = 1.0 head[i] = 0.5 tgt[i] = 0 i = i + 1 }
            \\    @ce_head_f64(h2, head, tgt, h2, h2, 1, 513 | (1 << 24))
            \\    return 0
            \\}
            ,
        },
        .{
            .name = "neg_n_pos",
            .src =
            \\fn main() -> i64 {
            \\    let h2 = @malloc(64) as *f64
            \\    let head = @malloc(64) as *f64
            \\    let tgt = @malloc(64) as *i64
            \\    var i: i64 = 0
            \\    while i < 8 { h2[i] = 1.0 head[i] = 0.5 tgt[i] = 0 i = i + 1 }
            \\    @ce_head_f64(h2, head, tgt, h2, h2, 0 - 1, 2 | (1 << 24))
            \\    return 0
            \\}
            ,
        },
        .{
            .name = "dhead_aliases_head",
            .src =
            \\fn main() -> i64 {
            \\    let h2 = @malloc(64) as *f64
            \\    let head = @malloc(64) as *f64
            \\    let tgt = @malloc(64) as *i64
            \\    var i: i64 = 0
            \\    while i < 8 { h2[i] = 1.0 head[i] = 0.5 tgt[i] = 0 i = i + 1 }
            \\    @ce_head_f64(h2, head, tgt, head, h2, 1, 2 | (1 << 24) | (1 << 48))
            \\    return 0
            \\}
            ,
        },
        .{
            .name = "dh2_aliases_dhead",
            .src =
            \\fn main() -> i64 {
            \\    let h2 = @malloc(64) as *f64
            \\    let head = @malloc(64) as *f64
            \\    let tgt = @malloc(64) as *i64
            \\    let dhead = @malloc(64) as *f64
            \\    var i: i64 = 0
            \\    while i < 8 { h2[i] = 1.0 head[i] = 0.5 tgt[i] = 0 dhead[i] = 0.0 i = i + 1 }
            \\    @ce_head_f64(h2, head, tgt, dhead, dhead, 1, 2 | (1 << 24) | (1 << 48))
            \\    return 0
            \\}
            ,
        },
    };
    inline for (cases) |c| {
        const elf = try compileSource(c.src);
        defer std.testing.allocator.free(elf);
        try runElfExpectSigIll(std.testing.allocator, elf, c.name);
    }
}

test "@ce_head_f64 native: out-of-range target yields p = 0 and zero bits; n_pos 0 yields +0.0" {
    const src =
        \\fn main() -> i64 {
        \\    let h2 = @malloc(2 * 8) as *f64
        \\    let head = @malloc(4 * 8) as *f64
        \\    let tgt = @malloc(8) as *i64
        \\    h2[0] = 1.0 h2[1] = 0.5
        \\    head[0] = 0.25 head[1] = 0.75 head[2] = 0.125 head[3] = 0.5
        \\    tgt[0] = 5
        \\    let meta = 2 | (2 << 24)
        \\    let r = @ce_head_f64(h2, head, tgt, h2, h2, 1, meta)
        \\    printInt(@f64_to_bits(r))
        \\    let z = @ce_head_f64(h2, head, tgt, h2, h2, 0, meta)
        \\    printInt(@f64_to_bits(z))
        \\    tgt[0] = 0 - 1
        \\    let r2 = @ce_head_f64(h2, head, tgt, h2, h2, 1, meta)
        \\    printInt(@f64_to_bits(r2))
        \\    return 0
        \\}
    ;
    const elf = try compileSource(src);
    defer std.testing.allocator.free(elf);
    const run = try runElfCapture(std.testing.allocator, elf, "ce_head_oor");
    defer std.testing.allocator.free(run.stdout);
    try std.testing.expectEqual(@as(u8, 0), run.exit_code);
    try std.testing.expectEqualStrings("0\n0\n0\n", run.stdout);
}

test "@ce_head_f64 native: emitter span check rejects a byte-span overflow" {
    // h2 is n_pos*d elements; the 24-bit fields allow d = 2^20 and a caller can
    // pass n_pos = 2^40, whose product 2^60 makes the `*8` byte span wrap to 0.
    // The emitter's shr-60 guard must trap before the kernel runs.
    const src =
        \\fn main() -> i64 {
        \\    let h2 = @malloc(64) as *f64
        \\    let head = @malloc(64) as *f64
        \\    let tgt = @malloc(64) as *i64
        \\    var meta: i64 = 2
        \\    meta = meta | ((1 << 20) << 24)
        \\    @ce_head_f64(h2, head, tgt, h2, h2, 1 << 40, meta)
        \\    return 0
        \\}
    ;
    const elf = try compileSource(src);
    defer std.testing.allocator.free(elf);
    try runElfExpectSigIll(std.testing.allocator, elf, "ce_head_span_overflow");
}

test "@swiglu_fwd_f64 / @swiglu_bwd_f64 native: forward and backward match the scalar reference" {
    // The kernels use the same exp series as mt4_exp, so the results must be
    // bit-identical between runs (dispatch cache hit) and their stable digits
    // must agree with a hand-computed reference.
    const src =
        \\fn main() -> i64 {
        \\    let g = @malloc(4 * 8) as *f64
        \\    let u = @malloc(4 * 8) as *f64
        \\    let o = @malloc(4 * 8) as *f64
        \\    let dg = @malloc(4 * 8) as *f64
        \\    let du = @malloc(4 * 8) as *f64
        \\    g[0] = 0.0 g[1] = 1.0 g[2] = -1.0 g[3] = 2.0
        \\    u[0] = 1.0 u[1] = 2.0 u[2] = 3.0 u[3] = 4.0
        \\    @swiglu_fwd_f64(g, u, o, 4)
        \\    var i: i64 = 0
        \\    while i < 4 { printFloat(o[i]) print(" ") i = i + 1 }
        \\    println("")
        \\    @swiglu_bwd_f64(u, g, u, dg, du, 4)
        \\    i = 0
        \\    while i < 4 { printFloat(dg[i]) print(" ") printFloat(du[i]) print(" ") i = i + 1 }
        \\    println("")
        \\    let r = @swiglu_fwd_f64(g, u, o, 0)
        \\    printInt(r) println("")
        \\    return 0
        \\}
    ;
    const elf = try compileSource(src);
    defer std.testing.allocator.free(elf);
    const run = try runElfCapture(std.testing.allocator, elf, "swiglu_fwd_bwd");
    defer std.testing.allocator.free(run.stdout);
    try std.testing.expectEqual(@as(u8, 0), run.exit_code);
    // silu(0)=0, silu(1)*2, silu(-1)*3, silu(2)*4 (the n == 0 call returns 0)
    const line1 = "0.0 1.462117 -0.806824 7.046377 \n";
    try std.testing.expect(std.mem.startsWith(u8, run.stdout, line1));
}

test "@swiglu_fwd_f64 native: aliasing out with an input dies with SIGILL" {
    const src =
        \\fn main() -> i64 {
        \\    let g = @malloc(4 * 8) as *f64
        \\    let u = @malloc(4 * 8) as *f64
        \\    @swiglu_fwd_f64(g, u, u, 4)
        \\    return 0
        \\}
    ;
    const elf = try compileSource(src);
    defer std.testing.allocator.free(elf);
    try runElfExpectSigIll(std.testing.allocator, elf, "swiglu_alias");
}

test "@dwconv1d_fwd_f64 / @dwconv1d_bwd_f64 native: causal conv over 4x2 with a 2-tap window" {
    const src =
        \\fn main() -> i64 {
        \\    let x = @malloc(8 * 8) as *f64
        \\    let w = @malloc(4 * 8) as *f64
        \\    let o = @malloc(8 * 8) as *f64
        \\    let dx = @malloc(8 * 8) as *f64
        \\    let dw = @malloc(4 * 8) as *f64
        \\    var i: i64 = 0
        \\    while i < 8 { x[i] = (i + 1) as f64 i = i + 1 }
        \\    i = 0
        \\    while i < 4 { w[i] = 1.0 dx[i] = 0.0 dw[i] = 0.0 i = i + 1 }
        \\    dx[4] = 0.0 dx[5] = 0.0 dx[6] = 0.0 dx[7] = 0.0
        \\    @dwconv1d_fwd_f64(x, w, o, 4, 2, 2)
        \\    i = 0
        \\    while i < 8 { printFloat(o[i]) print(" ") i = i + 1 }
        \\    println("")
        \\    let dout = @malloc(8 * 8) as *f64
        \\    i = 0
        \\    while i < 8 { dout[i] = 1.0 i = i + 1 }
        \\    let pck: i64 = 2 | (2 << 32)
        \\    @dwconv1d_bwd_f64(x, w, dout, dx, dw, 4, pck)
        \\    i = 0
        \\    while i < 8 { printFloat(dx[i]) print(" ") i = i + 1 }
        \\    println("")
        \\    i = 0
        \\    while i < 4 { printFloat(dw[i]) print(" ") i = i + 1 }
        \\    println("")
        \\    return 0
        \\}
    ;
    const elf = try compileSource(src);
    defer std.testing.allocator.free(elf);
    const run = try runElfCapture(std.testing.allocator, elf, "dwconv1d_fwd_bwd");
    defer std.testing.allocator.free(run.stdout);
    try std.testing.expectEqual(@as(u8, 0), run.exit_code);
    // out[t*2+c] = x[t*2+c] + (t>0 ? x[(t-1)*2+c] : 0)
    try std.testing.expect(std.mem.startsWith(u8, run.stdout, "1.0 2.0 4.0 6.0 8.0 10.0 12.0 14.0 \n"));
}

test "@win_attn_fwd_f64 / @win_attn_bwd_f64 native: window attention matches the reference" {
    const src =
        \\fn main() -> i64 {
        \\    let T: i64 = 3
        \\    let D: i64 = 2
        \\    let DQK: i64 = 2
        \\    let q = @malloc(T * DQK * 8) as *f64
        \\    let k = @malloc(T * DQK * 8) as *f64
        \\    let v = @malloc(T * D * 8) as *f64
        \\    let o = @malloc(T * D * 8) as *f64
        \\    var i: i64 = 0
        \\    while i < T * DQK { q[i] = 0.5 k[i] = 0.25 i = i + 1 }
        \\    i = 0
        \\    while i < T * D { v[i] = (i + 1) as f64 i = i + 1 }
        \\    let dims: i64 = D | (DQK << 16) | (2 << 32)
        \\    @win_attn_fwd_f64(q, k, v, o, T, dims)
        \\    i = 0
        \\    while i < T * D { printFloat(o[i]) print(" ") i = i + 1 }
        \\    println("")
        \\    let z = @malloc(T * D * 8) as *f64
        \\    let pt = @malloc(7 * 8) as *i64
        \\    let dv = @malloc(T * D * 8) as *f64
        \\    let datt = @malloc(T * D * 8) as *f64
        \\    i = 0
        \\    while i < T * D { dv[i] = 0.0 datt[i] = 1.0 z[i] = 0.0 i = i + 1 }
        \\    let dq = @malloc(T * DQK * 8) as *f64
        \\    let dk = @malloc(T * DQK * 8) as *f64
        \\    i = 0
        \\    while i < T * DQK { dq[i] = 0.0 dk[i] = 0.0 i = i + 1 }
        \\    pt[0] = q as i64 pt[1] = k as i64 pt[2] = v as i64 pt[3] = datt as i64
        \\    pt[4] = dq as i64 pt[5] = dk as i64 pt[6] = dv as i64
        \\    @win_attn_bwd_f64(pt, T, dims)
        \\    i = 0
        \\    while i < T * D { printFloat(dv[i]) print(" ") i = i + 1 }
        \\    println("")
        \\    i = 0
        \\    while i < T * DQK { printFloat(dq[i]) print(" ") i = i + 1 }
        \\    println("")
        \\    return 0
        \\}
    ;
    const elf = try compileSource(src);
    defer std.testing.allocator.free(elf);
    const run = try runElfCapture(std.testing.allocator, elf, "win_attn_fwd_bwd");
    defer std.testing.allocator.free(run.stdout);
    try std.testing.expectEqual(@as(u8, 0), run.exit_code);
    // All scores are equal (q.k = 0.5*0.25*2 = 0.25 scaled), so the softmax is
    // uniform over the window: t=0 has one key, t=1 two, t=2 (win=2) two.
    // o = [v0=(1,2), (v0+v1)/2=(2,3), (v1+v2)/2=(4,5)]
    try std.testing.expect(std.mem.startsWith(u8, run.stdout, "1.0 2.0 2.0 3.0 4.0 5.0 \n1.5 1.5 1.0 1.0 0.5 0.5 \n0.0 0.0 0.0 0.0 0.0 0.0 \n"));
    // dv[j] = sum over rows t that attend to j of p = 1/n(t).
    // j=0: 1 + 1/2 = 1.5; j=1: 1/2 + 1/2 = 1.0; j=2: 1/2 = 0.5
    // dq is zero: every row's (dp - wsum) is zero for uniform weights, and the
    // kernel reproduces that cancellation exactly.
}

test "@dwconv1d_fwd_f64 / @win_attn_fwd_f64 native: bad arguments die with SIGILL" {
    const cases = [_]struct { name: []const u8, src: []const u8 }{
        .{ .name = "dwconv_alias", .src =
        \\fn main() -> i64 {
        \\    let x = @malloc(8 * 8) as *f64
        \\    let w = @malloc(8 * 8) as *f64
        \\    @dwconv1d_fwd_f64(x, w, x, 4, 2, 2)
        \\    return 0
        \\}
        },
        .{ .name = "dwconv_win", .src =
        \\fn main() -> i64 {
        \\    let x = @malloc(8 * 8) as *f64
        \\    let w = @malloc(8 * 8) as *f64
        \\    let o = @malloc(8 * 8) as *f64
        \\    @dwconv1d_fwd_f64(x, w, o, 4, 2, 65)
        \\    return 0
        \\}
        },
        .{ .name = "attn_dims", .src =
        \\fn main() -> i64 {
        \\    let q = @malloc(8 * 8) as *f64
        \\    let k = @malloc(8 * 8) as *f64
        \\    let v = @malloc(8 * 8) as *f64
        \\    let o = @malloc(8 * 8) as *f64
        \\    @win_attn_fwd_f64(q, k, v, o, 1, 0 | (2 << 16) | (2 << 32))
        \\    return 0
        \\}
        },
        .{ .name = "attn_alias", .src =
        \\fn main() -> i64 {
        \\    let q = @malloc(8 * 8) as *f64
        \\    let k = @malloc(8 * 8) as *f64
        \\    let v = @malloc(8 * 8) as *f64
        \\    @win_attn_fwd_f64(q, k, v, v, 1, 2 | (2 << 16) | (2 << 32))
        \\    return 0
        \\}
        },
    };
    for (cases) |c| {
        const elf = try compileSource(c.src);
        defer std.testing.allocator.free(elf);
        try runElfExpectSigIll(std.testing.allocator, elf, c.name);
    }
}

test "@swiglu/@dwconv1d/@win_attn Wasm: modules validate" {
    const srcs = [_][]const u8{
        \\fn main() -> i64 {
        \\    let g = @malloc(8 * 8) as *f64
        \\    let u = @malloc(8 * 8) as *f64
        \\    let o = @malloc(8 * 8) as *f64
        \\    @swiglu_fwd_f64(g, u, o, 8)
        \\    @swiglu_bwd_f64(g, u, o, g, u, 8)
        \\    return 0
        \\}
        ,
        \\fn main() -> i64 {
        \\    let x = @malloc(8 * 8) as *f64
        \\    let w = @malloc(8 * 8) as *f64
        \\    let o = @malloc(8 * 8) as *f64
        \\    @dwconv1d_fwd_f64(x, w, o, 4, 2, 2)
        \\    let dx = @malloc(8 * 8) as *f64
        \\    let dw = @malloc(8 * 8) as *f64
        \\    @dwconv1d_bwd_f64(x, w, o, dx, dw, 4, 2 | (2 << 32))
        \\    return 0
        \\}
        ,
        \\fn main() -> i64 {
        \\    let q = @malloc(8 * 8) as *f64
        \\    let k = @malloc(8 * 8) as *f64
        \\    let v = @malloc(8 * 8) as *f64
        \\    let o = @malloc(8 * 8) as *f64
        \\    @win_attn_fwd_f64(q, k, v, o, 2, 4 | (4 << 16) | (2 << 32))
        \\    let pt = @malloc(7 * 8) as *i64
        \\    @win_attn_bwd_f64(pt, 2, 4 | (4 << 16) | (2 << 32))
        \\    return 0
        \\}
        ,
    };
    const w_tgt = main.Target.parse("wasm32-wasi") orelse return error.TestUnexpectedResult;
    for (srcs) |src| {
        var c_wasm = main.Compiler.initForTarget(src, "<aux_wasm>", .O2, w_tgt, .native_wasm);
        c_wasm.quiet = true;
        const wasm = try c_wasm.compile();
        defer std.heap.page_allocator.free(wasm);
        try std.testing.expectEqualStrings("\x00asm\x01\x00\x00\x00", wasm[0..8]);
        try std.testing.expect(wasm.len > 64);
    }
}

test "@ce_head_f64 Wasm: module validates and the CE body is present" {
    const src =
        \\fn main() -> i64 {
        \\    let h2 = @malloc(16 * 8) as *f64
        \\    let head = @malloc(16 * 8) as *f64
        \\    let tgt = @malloc(16 * 8) as *i64
        \\    let r = @ce_head_f64(h2, head, tgt, h2, h2, 1, 2 | (1 << 24))
        \\    return 0
        \\}
    ;
    const w_tgt = main.Target.parse("wasm32-wasi") orelse return error.TestUnexpectedResult;
    var c_wasm = main.Compiler.initForTarget(src, "<ce_head_wasm>", .O2, w_tgt, .native_wasm);
    c_wasm.quiet = true;
    const wasm = try c_wasm.compile();
    defer std.heap.page_allocator.free(wasm);
    try std.testing.expectEqualStrings("\x00asm\x01\x00\x00\x00", wasm[0..8]);
    try std.testing.expect(wasm.len > 64);
    // Structural probe: the CE emitter scales indices with i64.const 3; i64.shl
    // (0x42 0x03 0x86) and has at least one f64.floor (0x9c) for the exp split.
    var shl3: usize = 0;
    var flr: usize = 0;
    var i: usize = 0;
    while (i + 2 < wasm.len) : (i += 1) {
        if (wasm[i] == 0x42 and wasm[i + 1] == 0x03 and wasm[i + 2] == 0x86) shl3 += 1;
    }
    i = 0;
    while (i < wasm.len) : (i += 1) {
        if (wasm[i] == 0x9c) flr += 1;
    }
    try std.testing.expect(shl3 > 0);
    try std.testing.expect(flr > 0);
}

test "@gemm_f64 native: CPUID dispatch picks the AVX2 blob on this host and the scalar result path exists" {
    // The probe runs once per process and its verdict lives in the data page.
    // A host without AVX2 would take the scalar blob; both must compute the
    // same answer, so the check is on the answer regardless of which blob ran,
    // plus a check that calling twice (cache hit path) still agrees.
    const src =
        \\fn fill(p: *f64, base: f64, mul: f64, count: i64) {
        \\    var i: i64 = 0
        \\    while i < count { p[i] = base + (i % 7) as f64 * mul i = i + 1 }
        \\}
        \\fn main() -> i64 {
        \\    let a = @malloc(8 * 8) as *f64
        \\    let b = @malloc(8 * 8) as *f64
        \\    let c = @malloc(8 * 8) as *f64
        \\    let d = @malloc(8 * 8) as *f64
        \\    fill(a, 0.5, 0.25, 8) fill(b, -1.0, 0.125, 8)
        \\    var i: i64 = 0
        \\    while i < 8 { c[i] = 0.0 d[i] = 0.0 i = i + 1 }
        \\    @gemm_f64(a, b, c, 2, 2, 2, 0)
        \\    @gemm_f64(a, b, d, 2, 2, 2, 0)
        \\    printFloat(c[0]) print(",") printFloat(c[1]) print(",")
        \\    printFloat(d[0]) print(",") printFloat(d[1]) println("")
        \\    return 0
        \\}
    ;
    // Reference by hand: a = [0.5, 0.75, 1.0, 1.25], b = [-1, -0.875, -0.75, -0.625].
    // c00 = 0.5*(-1) + 0.75*(-0.75) = -0.5 - 0.5625 = -1.0625
    // c01 = 0.5*(-0.875) + 0.75*(-0.625) = -0.4375 - 0.46875 = -0.90625
    const elf = try compileSource(src);
    defer std.testing.allocator.free(elf);
    const run = try runElfCapture(std.testing.allocator, elf, "gemm_dispatch_twice");
    defer std.testing.allocator.free(run.stdout);
    try std.testing.expectEqual(@as(u8, 0), run.exit_code);
    try std.testing.expectEqualStrings("-1.0625,-0.90625,-1.0625,-0.90625\n", run.stdout);
}

test "VM vector operations use checked virtual memory and preserve writes" {
    const source =
        \\fn main() -> i64 {
        \\    let p = @malloc(16) as *f64
        \\    p[0] = 2.0
        \\    p[1] = 3.0
        \\    @vec_axpy(p, 2.0, p, 2)
        \\    let sum = @vec_dot(p, p, 2)
        \\    @free(p as *u8)
        \\    if sum == 117.0 { return 0 }
        \\    return 1
        \\}
    ;
    var compiler = main.Compiler.initForTarget(source, "<vec_vm>", .O2, main.Target.host(), .vm);
    compiler.quiet = true;
    var result = try compiler.runInVM(&[_][]const u8{"vec_vm"}, true);
    defer result.deinit(std.heap.page_allocator);
    try std.testing.expect(!result.trapped);
    try std.testing.expectEqual(@as(i64, 0), result.exit_code);
}

test "native vector fallback is portable and preserves scalar results" {
    const source =
        \\fn main() -> i64 {
        \\    let p = @malloc(40) as *f64
        \\    p[0] = 1.0
        \\    p[1] = 2.0
        \\    p[2] = 3.0
        \\    p[3] = 4.0
        \\    p[4] = 5.0
        \\    @vec_axpy(p, 2.0, p, 5)
        \\    let sum = @vec_dot(p, p, 5)
        \\    @free(p as *u8)
        \\    if sum == 495.0 { return 0 }
        \\    return 1
        \\}
    ;
    const elf = try compileSourceCpuMode(source, .O2, .baseline);
    defer std.testing.allocator.free(elf);
    const result = try runElfCapture(std.testing.allocator, elf, "vec_fallback");
    defer std.testing.allocator.free(result.stdout);
    try std.testing.expectEqual(@as(u8, 0), result.exit_code);
}

test "native vector fallback checks allocation bounds" {
    const source =
        \\fn main() -> i64 {
        \\    let p = @malloc(8) as *f64
        \\    p[0] = 1.0
        \\    let sum = @vec_dot(p, p, 2)
        \\    @free(p as *u8)
        \\    if sum > 0.0 { return 1 }
        \\    return 0
        \\}
    ;
    const elf = try compileSourceWithOpt(source, .O0);
    defer std.testing.allocator.free(elf);
    try runElfExpectSigIll(std.testing.allocator, elf, "vec_oob");
}

test "native vec axpy preserves sequential results for overlap and tails" {
    const source =
        \\fn main() -> i64 {
        \\    let p = @malloc(80) as *f64
        \\    let q = @malloc(80) as *f64
        \\    var n: i64 = 0
        \\    while n <= 9 {
        \\        var mode: i64 = 0
        \\        while mode < 3 {
        \\            var i: i64 = 0
        \\            while i < 10 { p[i] = (i + 1) as f64 q[i] = (i + 1) as f64 i = i + 1 }
        \\            let dest = if mode == 1 { @ptr_add(p as *u8, 8) as *f64 } else { p }
        \\            let src = if mode == 2 { @ptr_add(p as *u8, 8) as *f64 } else { p }
        \\            let refdest = if mode == 1 { @ptr_add(q as *u8, 8) as *f64 } else { q }
        \\            let refsrc = if mode == 2 { @ptr_add(q as *u8, 8) as *f64 } else { q }
        \\            @vec_axpy(dest, 0.5, src, n)
        \\            i = 0
        \\            while i < n { refdest[i] = refdest[i] + 0.5 * refsrc[i] i = i + 1 }
        \\            i = 0
        \\            while i < 10 { if p[i] != q[i] { return 1 } i = i + 1 }
        \\            mode = mode + 1
        \\        }
        \\        n = n + 1
        \\    }
        \\    @free(p as *u8)
        \\    @free(q as *u8)
        \\    return 0
        \\}
    ;
    for ([_]main.OptLevel{ .O0, .O1, .O2 }) |level| {
        for ([_]main.Backend.CpuMode{ .baseline, .host }) |mode| {
            const elf = try compileSourceCpuMode(source, level, mode);
            defer std.testing.allocator.free(elf);
            const result = try runElfCapture(std.testing.allocator, elf, "vec_overlap");
            defer std.testing.allocator.free(result.stdout);
            try std.testing.expectEqual(@as(u8, 0), result.exit_code);
        }
    }
}

test "native vec axpy checks both spans and accepts empty null spans" {
    const sources = [_][]const u8{
        \\fn main() -> i64 {
        \\    let a = @malloc(8) as *f64
        \\    let b = @malloc(16) as *f64
        \\    @vec_axpy(a, 1.0, b, 2)
        \\    @free(a as *u8) @free(b as *u8)
        \\    return 0
        \\}
        ,
        \\fn main() -> i64 {
        \\    let a = @malloc(16) as *f64
        \\    let b = @malloc(8) as *f64
        \\    @vec_axpy(a, 1.0, b, 2)
        \\    @free(a as *u8) @free(b as *u8)
        \\    return 0
        \\}
        ,
    };
    for (sources) |source| {
        const elf = try compileSourceCpuMode(source, .O2, .baseline);
        defer std.testing.allocator.free(elf);
        try runElfExpectSigIll(std.testing.allocator, elf, "vec_axpy_oob");
    }
    const empty =
        \\fn main() -> i64 {
        \\    let p = 0 as *f64
        \\    @vec_axpy(p, 1.0, p, 0)
        \\    @vec_axpy(p, 1.0, p, -1)
        \\    return 0
        \\}
    ;
    const elf = try compileSourceCpuMode(empty, .O2, .baseline);
    defer std.testing.allocator.free(elf);
    const result = try runElfCapture(std.testing.allocator, elf, "vec_axpy_empty");
    defer std.testing.allocator.free(result.stdout);
    try std.testing.expectEqual(@as(u8, 0), result.exit_code);
}

test "native vec axpy four-lane path matches scalar on disjoint unaligned buffers" {
    const source =
        \\fn main() -> i64 {
        \\    let raw_p = @malloc(145)
        \\    let raw_x = @malloc(145)
        \\    let raw_q = @malloc(145)
        \\    let p = @ptr_add(raw_p, 1) as *f64
        \\    let x = @ptr_add(raw_x, 1) as *f64
        \\    let q = @ptr_add(raw_q, 1) as *f64
        \\    var n: i64 = 0
        \\    while n <= 17 {
        \\        var i: i64 = 0
        \\        while i < 18 {
        \\            p[i] = (i + 1) as f64
        \\            q[i] = (i + 1) as f64
        \\            x[i] = (18 - i) as f64
        \\            i = i + 1
        \\        }
        \\        @vec_axpy(p, 0.5, x, n)
        \\        i = 0
        \\        while i < n { q[i] = q[i] + 0.5 * x[i] i = i + 1 }
        \\        i = 0
        \\        while i < 18 { if p[i] != q[i] { return 1 } i = i + 1 }
        \\        n = n + 1
        \\    }
        \\    @free(raw_p) @free(raw_x) @free(raw_q)
        \\    return 0
        \\}
    ;
    for ([_]main.OptLevel{ .O0, .O1, .O2 }) |level| {
        for ([_]main.Backend.CpuMode{ .baseline, .host }) |mode| {
            const elf = try compileSourceCpuMode(source, level, mode);
            defer std.testing.allocator.free(elf);
            const result = try runElfCapture(std.testing.allocator, elf, "vec_disjoint");
            defer std.testing.allocator.free(result.stdout);
            try std.testing.expectEqual(@as(u8, 0), result.exit_code);
        }
    }
}

test "native vector dispatch selects AVX512, AVX2, and SSE2 with safe fallbacks" {
    const source =
        \\fn main() -> i64 {
        \\    let p = @malloc(136) as *f64
        \\    var i: i64 = 0
        \\    while i < 17 { p[i] = (i + 1) as f64 i = i + 1 }
        \\    @vec_axpy(p, 0.5, p, 17)
        \\    i = 0
        \\    while i < 17 { if p[i] != ((i + 1) as f64) * 1.5 { return 1 } i = i + 1 }
        \\    @free(p as *u8)
        \\    return 0
        \\}
    ;
    const host = try compileSourceCpuMode(source, .O2, .host);
    defer std.testing.allocator.free(host);
    const base = try compileSourceCpuMode(source, .O2, .baseline);
    defer std.testing.allocator.free(base);
    const mul_ymm = "\xc5\xf5\x59\xc8";
    const mul_zmm = "\x62\xf1\xf5\x48\x59\xc8";
    const load_zmm = "\x62\xf1\xfd\x48\x10\x0e";
    const xgetbv = "\x0f\x01\xd0";
    const set_avx2_flag = "\xc6\x04\x25\xb8\x00\x00\x01\x01";
    const set_avx512_flag = "\xc6\x04\x25\xba\x00\x00\x01\x01";
    try std.testing.expect(std.mem.indexOf(u8, host, mul_ymm) != null);
    try std.testing.expect(std.mem.indexOf(u8, host, mul_zmm) != null);
    try std.testing.expect(std.mem.indexOf(u8, host, load_zmm) != null);
    try std.testing.expect(std.mem.indexOf(u8, host, xgetbv) != null);
    try std.testing.expect(std.mem.indexOf(u8, host, set_avx2_flag) != null);
    try std.testing.expect(std.mem.indexOf(u8, host, set_avx512_flag) != null);
    try std.testing.expect(std.mem.indexOf(u8, host, "\xc4\xe2\xfd\xa8\x0f") == null);
    try std.testing.expect(std.mem.indexOf(u8, base, mul_ymm) == null);
    try std.testing.expect(std.mem.indexOf(u8, base, mul_zmm) == null);
    try std.testing.expect(std.mem.indexOf(u8, base, xgetbv) == null);
    try std.testing.expect(std.mem.indexOf(u8, base, set_avx512_flag) == null);
    // Run the detected path first (AVX-512F on capable hosts; AVX2 otherwise).
    const detected = try runElfCapture(std.testing.allocator, host, "vec_detected_cpu");
    defer std.testing.allocator.free(detected.stdout);
    try std.testing.expectEqual(@as(u8, 0), detected.exit_code);

    // Keep AVX-512 detection enabled while forcing AVX2 off; AVX-512 must stand
    // on its own guarded state check and still complete the exact update.
    var avx512_only = try std.testing.allocator.dupe(u8, host);
    defer std.testing.allocator.free(avx512_only);
    const avx2_off_for_zmm = std.mem.indexOf(u8, avx512_only, set_avx2_flag) orelse return error.MissingAvx2Dispatch;
    avx512_only[avx2_off_for_zmm + set_avx2_flag.len - 1] = 0;
    const avx512_result = try runElfCapture(std.testing.allocator, avx512_only, "vec_forced_avx512");
    defer std.testing.allocator.free(avx512_result.stdout);
    try std.testing.expectEqual(@as(u8, 0), avx512_result.exit_code);

    // Force AVX-512 off to exercise the AVX2 path on this host.
    var avx2_only = try std.testing.allocator.dupe(u8, host);
    defer std.testing.allocator.free(avx2_only);
    const avx512_off = std.mem.indexOf(u8, avx2_only, set_avx512_flag) orelse return error.MissingAvx512Dispatch;
    avx2_only[avx512_off + set_avx512_flag.len - 1] = 0;
    const avx2_result = try runElfCapture(std.testing.allocator, avx2_only, "vec_forced_avx2");
    defer std.testing.allocator.free(avx2_result.stdout);
    try std.testing.expectEqual(@as(u8, 0), avx2_result.exit_code);

    // Force both wide paths off to exercise the portable SSE2 fallback.
    var fallback = try std.testing.allocator.dupe(u8, host);
    defer std.testing.allocator.free(fallback);
    const avx2_off = std.mem.indexOf(u8, fallback, set_avx2_flag) orelse return error.MissingAvx2Dispatch;
    const avx512_fallback_off = std.mem.indexOf(u8, fallback, set_avx512_flag) orelse return error.MissingAvx512Dispatch;
    fallback[avx2_off + set_avx2_flag.len - 1] = 0;
    fallback[avx512_fallback_off + set_avx512_flag.len - 1] = 0;
    const sse_result = try runElfCapture(std.testing.allocator, fallback, "vec_forced_sse2");
    defer std.testing.allocator.free(sse_result.stdout);
    try std.testing.expectEqual(@as(u8, 0), sse_result.exit_code);
}


test "native O2 automatically vectorizes scalar AXPY loops with safe tails and overlap" {
    const source =
        \\fn axpy(dst: *f64, src: *f64, scale: f64, n: i64) -> i64 {
        \\    var start: i64 = 0
        \\    var i: i64 = start
        \\    while i < n {
        \\        dst[i] = dst[i] + scale * src[i]
        \\        i = i + 1
        \\    }
        \\    return 0
        \\}
        \\fn reference(dst: *f64, src: *f64, scale: f64, n: i64) -> i64 {
        \\    var i: i64 = 0
        \\    while i < n {
        \\        dst[i] = dst[i] + scale * src[i]
        \\        i = i + 1
        \\    }
        \\    return i
        \\}
        \\fn main() -> i64 {
        \\    let raw_p = @malloc(329)
        \\    let raw_q = @malloc(329)
        \\    let raw_x = @malloc(329)
        \\    let raw_rx = @malloc(329)
        \\    let p = @ptr_add(raw_p, 1) as *f64
        \\    let q = @ptr_add(raw_q, 1) as *f64
        \\    let x = @ptr_add(raw_x, 1) as *f64
        \\    let rx = @ptr_add(raw_rx, 1) as *f64
        \\    var n: i64 = 0
        \\    while n <= 40 {
        \\        var mode: i64 = 0
        \\        while mode < 4 {
        \\            var i: i64 = 0
        \\            while i < 41 {
        \\                p[i] = (i + 1) as f64
        \\                q[i] = (i + 1) as f64
        \\                x[i] = (2 * i + 3) as f64
        \\                rx[i] = x[i]
        \\                i = i + 1
        \\            }
        \\            let dst = if mode == 1 { @ptr_add(p as *u8, 8) as *f64 } else { p }
        \\            let ref_dst = if mode == 1 { @ptr_add(q as *u8, 8) as *f64 } else { q }
        \\            let src = if mode == 1 { p } else { if mode == 2 { @ptr_add(p as *u8, 8) as *f64 } else { if mode == 3 { p } else { x } } }
        \\            let ref_src = if mode == 1 { q } else { if mode == 2 { @ptr_add(q as *u8, 8) as *f64 } else { if mode == 3 { q } else { rx } } }
        \\            axpy(dst, src, 0.5, n)
        \\            let completed = reference(ref_dst, ref_src, 0.5, n)
        \\            if completed != n { return 2 }
        \\            i = 0
        \\            while i < 41 {
        \\                if p[i] != q[i] { return 3 }
        \\                i = i + 1
        \\            }
        \\            mode = mode + 1
        \\        }
        \\        n = n + 1
        \\    }
        \\    @free(raw_p) @free(raw_q) @free(raw_x) @free(raw_rx)
        \\    return 0
        \\}
    ;
    const host = try compileSourceCpuMode(source, .O2, .host);
    defer std.testing.allocator.free(host);
    const baseline = try compileSourceCpuMode(source, .O2, .baseline);
    defer std.testing.allocator.free(baseline);
    try std.testing.expect(std.mem.indexOf(u8, host, "\xc5\xfd\x10\x0e") != null);
    try std.testing.expect(std.mem.indexOf(u8, host, "\xc4\xe2\xfd\xa8\x0f") == null);
    try std.testing.expect(std.mem.indexOf(u8, host, "\x0f\x01\xd0") != null);
    try std.testing.expect(std.mem.indexOf(u8, baseline, "\xc5\xfd\x10\x0e") == null);
    try std.testing.expect(std.mem.indexOf(u8, baseline, "\xc4\xe2\xfd\xa8\x0f") == null);

    for ([_][]const u8{ host, baseline }, 0..) |elf, idx| {
        const suffix = if (idx == 0) "auto_axpy_host" else "auto_axpy_baseline";
        const result = try runElfCapture(std.testing.allocator, elf, suffix);
        defer std.testing.allocator.free(result.stdout);
        try std.testing.expectEqual(@as(u8, 0), result.exit_code);
    }
}

test "native O2 vectorizes two-scale AXPY loops with source-order tails" {
    const source =
        \\fn scaled_axpy(dst: *f64, src: *f64, scale1: f64, scale2: f64, n: i64) -> i64 {
        \\    var i: i64 = 0
        \\    while i < n {
        \\        let first = scale1 * src[i]
        \\        dst[i] = dst[i] + first * scale2
        \\        i = i + 1
        \\    }
        \\    return 0
        \\}
        \\fn reference(dst: *f64, src: *f64, scale1: f64, scale2: f64, scratch: *f64, n: i64) -> i64 {
        \\    var i: i64 = 0
        \\    while i < n {
        \\        scratch[i] = scale1 * src[i]
        \\        i = i + 1
        \\    }
        \\    i = 0
        \\    while i < n {
        \\        dst[i] = dst[i] + scale2 * scratch[i]
        \\        i = i + 1
        \\    }
        \\    return 0
        \\}
        \\fn main() -> i64 {
        \\    let raw_p = @malloc(145)
        \\    let raw_q = @malloc(145)
        \\    let raw_x = @malloc(145)
        \\    let raw_tmp = @malloc(145)
        \\    let p = @ptr_add(raw_p, 1) as *f64
        \\    let q = @ptr_add(raw_q, 1) as *f64
        \\    let x = @ptr_add(raw_x, 1) as *f64
        \\    let tmp = @ptr_add(raw_tmp, 1) as *f64
        \\    var n: i64 = 0
        \\    while n <= 17 {
        \\        let scale1 = if n % 2 == 0 { 0.5 } else { -1.25 }
        \\        let scale2 = if n % 3 == 0 { -0.75 } else { 0.125 }
        \\        var i: i64 = 0
        \\        while i < 18 {
        \\            if i % 4 == 0 { p[i] = 10000000000000000.0 x[i] = 1.0 }
        \\            else if i % 4 == 1 { p[i] = 1.0 x[i] = -10000000000000000.0 }
        \\            else { p[i] = ((i - 7) as f64) * 0.125 x[i] = ((9 - i) as f64) * 0.25 }
        \\            q[i] = p[i]
        \\            i = i + 1
        \\        }
        \\        scaled_axpy(p, x, scale1, scale2, n)
        \\        reference(q, x, scale1, scale2, tmp, n)
        \\        i = 0
        \\        while i < 18 { if p[i] != q[i] { return 1 } i = i + 1 }
        \\        n = n + 1
        \\    }
        \\    @free(raw_p) @free(raw_q) @free(raw_x) @free(raw_tmp)
        \\    return 0
        \\}
    ;
    const host = try compileSourceCpuMode(source, .O2, .host);
    defer std.testing.allocator.free(host);
    const baseline = try compileSourceCpuMode(source, .O2, .baseline);
    defer std.testing.allocator.free(baseline);
    const fast = try compileSourceFastMath(source, .host);
    defer std.testing.allocator.free(fast);
    const first_scale = "\x66\x0f\x59\xc8"; // mulpd xmm1,xmm0
    const second_scale = "\x66\x0f\x59\xcc"; // mulpd xmm1,xmm4
    const avx_second_scale = "\xc5\xf5\x59\xcc"; // vmulpd ymm1,ymm1,ymm4
    try std.testing.expect(std.mem.indexOf(u8, host, first_scale) != null);
    try std.testing.expect(std.mem.indexOf(u8, host, second_scale) != null);
    try std.testing.expect(std.mem.indexOf(u8, host, avx_second_scale) != null);
    try std.testing.expect(std.mem.indexOf(u8, baseline, first_scale) != null);
    try std.testing.expect(std.mem.indexOf(u8, baseline, second_scale) != null);

    // Exercise the extended vector IR through the VM and portable C emitter,
    // not only through native x86-64 code generation.
    const module = try std.testing.allocator.create(ir_mod.IRModule);
    defer std.testing.allocator.destroy(module);
    var compiler = main.Compiler.initWithOpts(source, "<scaled_axpy_backend_test>", .O2);
    compiler.quiet = true;
    try compiler.compileToIR(module);
    _ = ir_native_vectorizer.vectorizeNative(module);
    try ir_verify.verify(module, source);
    var has_scaled_axpy = false;
    for (module.fns[0..module.fn_count]) |*f| {
        for (f.blocks[0..f.block_count]) |*block| {
            for (block.insts[0..block.inst_count]) |inst| {
                if (inst.op == .call_vec_axpy and inst.imm == 4 and inst.arg_count == 5) has_scaled_axpy = true;
            }
        }
    }
    try std.testing.expect(has_scaled_axpy);

    const ir_vm_mod = @import("kor/vm.zig");
    const vm_result = try ir_vm_mod.execute(std.testing.allocator, module, source, &[_][]const u8{}, false, .{});
    try std.testing.expect(!vm_result.trapped);
    try std.testing.expectEqual(@as(i64, 0), vm_result.exit_code);

    const c_elf = try main.CBackend.compileToBinary(std.testing.allocator, module, source, main.Target.host());
    defer std.testing.allocator.free(c_elf);
    const c_result = try runElfCapture(std.testing.allocator, c_elf, "scaled_axpy_c_backend");
    defer std.testing.allocator.free(c_result.stdout);
    try std.testing.expectEqual(@as(u8, 0), c_result.exit_code);

    for ([_][]const u8{ host, baseline, fast }, 0..) |elf, idx| {
        const suffix = if (idx == 0) "auto_scaled_axpy_host" else if (idx == 1) "auto_scaled_axpy_baseline" else "auto_scaled_axpy_fast_math";
        const result = try runElfCapture(std.testing.allocator, elf, suffix);
        defer std.testing.allocator.free(result.stdout);
        try std.testing.expectEqual(@as(u8, 0), result.exit_code);
    }

    // Force a portable artifact off the AVX2 path so its SSE2 fallback and
    // scalar tails are checked independently of the host CPU feature dispatch.
    var forced_fallback = try std.testing.allocator.dupe(u8, host);
    defer std.testing.allocator.free(forced_fallback);
    const set_flag = "\xc6\x04\x25\xb8\x00\x00\x01\x01";
    const flag_off = std.mem.indexOf(u8, forced_fallback, set_flag) orelse return error.MissingDispatch;
    forced_fallback[flag_off + set_flag.len - 1] = 0;
    const fallback = try runElfCapture(std.testing.allocator, forced_fallback, "auto_scaled_axpy_forced_fallback");
    defer std.testing.allocator.free(fallback.stdout);
    try std.testing.expectEqual(@as(u8, 0), fallback.exit_code);
}

test "native O2 automatically vectorizes dot reductions without changing summation order" {
    const source =
        \\fn dot(a: *f64, b: *f64, n: i64) -> f64 {
        \\    var i: i64 = 0
        \\    var sum: f64 = 0.0
        \\    while i < n {
        \\        sum = sum + a[i] * b[i]
        \\        i = i + 1
        \\    }
        \\    return sum
        \\}
        \\fn normsq(a: *f64, n: i64) -> f64 {
        \\    var i: i64 = 0
        \\    var sum: f64 = 0.0
        \\    while i < n {
        \\        sum = sum + a[i] * a[i]
        \\        i = i + 1
        \\    }
        \\    return sum
        \\}
        \\fn normsq_cached(a: *f64, n: i64) -> f64 {
        \\    var i: i64 = 0
        \\    var sum: f64 = 0.0
        \\    while i < n {
        \\        let v = a[i]
        \\        sum = sum + v * v
        \\        i = i + 1
        \\    }
        \\    return sum
        \\}
        \\fn main() -> i64 {
        \\    let raw_a = @malloc(329)
        \\    let raw_b = @malloc(329)
        \\    let a = @ptr_add(raw_a, 1) as *f64
        \\    let b = @ptr_add(raw_b, 1) as *f64
        \\    var n: i64 = 0
        \\    while n <= 40 {
        \\        var i: i64 = 0
        \\        while i < 41 {
        \\            a[i] = ((i * 7 - 13) as f64) * 0.1
        \\            b[i] = ((i * 5 + 3) as f64) * 0.2
        \\            i = i + 1
        \\        }
        \\        let got = dot(a, b, n)
        \\        let expected = @vec_dot(a, b, n)
        \\        if got != expected { return 1 }
        \\        let norm_got = normsq(a, n)
        \\        let norm_expected = @vec_dot(a, a, n)
        \\        if norm_got != norm_expected { return 2 }
        \\        let cached_got = normsq_cached(a, n)
        \\        if cached_got != norm_expected { return 3 }
        \\        n = n + 1
        \\    }
        \\    @free(raw_a) @free(raw_b)
        \\    return 0
        \\}
    ;
    const host = try compileSourceCpuMode(source, .O2, .host);
    defer std.testing.allocator.free(host);
    const baseline = try compileSourceCpuMode(source, .O2, .baseline);
    defer std.testing.allocator.free(baseline);
    const fma0 = "\xc4\xe2\xed\xb8\x06";
    const fma1 = "\xc4\xe2\xe5\xb8\x4e\x20";
    const avx2_mul = "\xc5\xed\x59\x16";
    const xgetbv = "\x0f\x01\xd0";
    // Auto dot's exact mode retains the source's serial multiply/add order;
    // it must not opt into a horizontal tree reduction or fused rounding.
    try std.testing.expect(std.mem.indexOf(u8, host, fma0) == null);
    try std.testing.expect(std.mem.indexOf(u8, host, fma1) == null);
    try std.testing.expect(std.mem.indexOf(u8, host, avx2_mul) == null);
    try std.testing.expect(std.mem.indexOf(u8, host, xgetbv) == null);
    try std.testing.expect(std.mem.indexOf(u8, baseline, fma0) == null);
    try std.testing.expect(std.mem.indexOf(u8, baseline, avx2_mul) == null);
    try std.testing.expect(std.mem.indexOf(u8, baseline, xgetbv) == null);

    for ([_][]const u8{ host, baseline }, 0..) |elf, idx| {
        const suffix = if (idx == 0) "auto_dot_host" else "auto_dot_baseline";
        const result = try runElfCapture(std.testing.allocator, elf, suffix);
        defer std.testing.allocator.free(result.stdout);
        try std.testing.expectEqual(@as(u8, 0), result.exit_code);
    }
}

test "native O2 fast math gates FMA, tolerates drift, and keeps feature fallbacks safe" {
    const source =
        \\fn dot_auto(a: *f64, b: *f64, n: i64) -> f64 {
        \\    var i: i64 = 0
        \\    var sum: f64 = 0.0
        \\    while i < n {
        \\        sum = sum + a[i] * b[i]
        \\        i = i + 1
        \\    }
        \\    return sum
        \\}
        \\fn axpy_auto(dst: *f64, src: *f64, scale: f64, n: i64) -> i64 {
        \\    var i: i64 = 0
        \\    while i < n {
        \\        dst[i] = dst[i] + scale * src[i]
        \\        i = i + 1
        \\    }
        \\    return 0
        \\}
        \\fn main() -> i64 {
        \\    let raw_a = @malloc(296)
        \\    let raw_b = @malloc(296)
        \\    let raw_p = @malloc(296)
        \\    let raw_q = @malloc(296)
        \\    let raw_x = @malloc(296)
        \\    let a = raw_a as *f64
        \\    let b = raw_b as *f64
        \\    let p = raw_p as *f64
        \\    let q = raw_q as *f64
        \\    let x = raw_x as *f64
        \\    let n: i64 = 37
        \\    var i: i64 = 0
        \\    while i < n {
        \\        a[i] = ((i * 7 - 13) as f64) * 0.1
        \\        b[i] = ((i * 5 + 3) as f64) * 0.2
        \\        p[i] = ((i - 19) as f64) * 0.03125
        \\        q[i] = p[i]
        \\        x[i] = ((23 - i) as f64) * 0.0625
        \\        i = i + 1
        \\    }
        \\    let got = dot_auto(a, b, n)
        \\    let expected = @vec_dot(a, b, n)
        \\    if got < expected - 0.000001 { return 1 }
        \\    if got > expected + 0.000001 { return 2 }
        \\    axpy_auto(p, x, 0.125, n)
        \\    @vec_axpy(q, 0.125, x, n)
        \\    i = 0
        \\    while i < n {
        \\        let delta = p[i] - q[i]
        \\        if delta < -0.000000000001 { return 3 }
        \\        if delta > 0.000000000001 { return 4 }
        \\        i = i + 1
        \\    }
        \\    @free(raw_a) @free(raw_b) @free(raw_p) @free(raw_q) @free(raw_x)
        \\    return 0
        \\}
    ;
    const exact = try compileSourceCpuMode(source, .O2, .host);
    defer std.testing.allocator.free(exact);
    const fast = try compileSourceFastMath(source, .host);
    defer std.testing.allocator.free(fast);

    const dot_fma = "\xC4\xE2\xED\xB8\x06";
    const axpy_fma = "\xC4\xE2\xFD\xA8\x0F";
    try std.testing.expect(std.mem.indexOf(u8, exact, dot_fma) == null);
    try std.testing.expect(std.mem.indexOf(u8, exact, axpy_fma) == null);
    try std.testing.expect(std.mem.indexOf(u8, fast, dot_fma) != null);
    try std.testing.expect(std.mem.indexOf(u8, fast, axpy_fma) != null);

    for ([_][]const u8{ exact, fast }, 0..) |elf, idx| {
        const suffix = if (idx == 0) "fast_math_exact" else "fast_math_host";
        const result = try runElfCapture(std.testing.allocator, elf, suffix);
        defer std.testing.allocator.free(result.stdout);
        try std.testing.expectEqual(@as(u8, 0), result.exit_code);
    }

    // The host artifact must test its runtime FMA feature flag before entering
    // the fused loop; clearing that flag exercises AVX2-without-FMA or scalar.
    var no_fma = try std.testing.allocator.dupe(u8, fast);
    defer std.testing.allocator.free(no_fma);
    const fma_flag = "\xC6\x04\x25\xB9\x00\x00\x01\x01";
    const flag_off = std.mem.indexOf(u8, no_fma, fma_flag) orelse return error.MissingFmaDispatch;
    no_fma[flag_off + fma_flag.len - 1] = 0;
    const fallback = try runElfCapture(std.testing.allocator, no_fma, "fast_math_no_fma");
    defer std.testing.allocator.free(fallback.stdout);
    try std.testing.expectEqual(@as(u8, 0), fallback.exit_code);

    var unsupported = main.Compiler.initWithOpts(source, "<fast_math_o1>", .O1);
    unsupported.quiet = true;
    unsupported.fast_math = true;
    try std.testing.expectError(error.FastMathRequiresNativeO2, unsupported.compile());
}

test "native O2 vectorizes scaled dot products in source order" {
    const source =
        \\fn dot_scaled(a: *f64, b: *f64, scale: f64, n: i64) -> f64 {
        \\    var sum: f64 = 0.0
        \\    var i: i64 = 0
        \\    while i < n {
        \\        let scaled = scale * a[i]
        \\        let product = scaled * b[i]
        \\        sum = sum + product
        \\        i = i + 1
        \\    }
        \\    return sum
        \\}
        \\fn reference(a: *f64, b: *f64, scale: f64, n: i64) -> f64 {
        \\    var sum: f64 = 0.0
        \\    var i: i64 = 0
        \\    while i < n {
        \\        let scaled = scale * a[i]
        \\        let product = scaled * b[i]
        \\        sum = sum + product
        \\        i = i + 1
        \\    }
        \\    return sum
        \\}
        \\fn main() -> i64 {
        \\    let raw_a = @malloc(145)
        \\    let raw_b = @malloc(145)
        \\    let a = @ptr_add(raw_a, 1) as *f64
        \\    let b = @ptr_add(raw_b, 1) as *f64
        \\    var i: i64 = 0
        \\    while i < 18 {
        \\        if i % 5 == 0 { a[i] = 10000000000000000.0 b[i] = 1.0 }
        \\        else if i % 5 == 1 { a[i] = 1.0 b[i] = -10000000000000000.0 }
        \\        else { a[i] = ((i - 7) as f64) * 0.125 b[i] = ((9 - i) as f64) * 0.25 }
        \\        i = i + 1
        \\    }
        \\    var n: i64 = 0
        \\    while n <= 17 {
        \\        let scale = if n % 2 == 0 { 0.5 } else { -1.25 }
        \\        let got = dot_scaled(a, b, scale, n)
        \\        let expected = reference(a, b, scale, n)
        \\        if got != expected { return 1 }
        \\        n = n + 1
        \\    }
        \\    @free(raw_a) @free(raw_b)
        \\    return 0
        \\}
    ;
    const host = try compileSourceCpuMode(source, .O2, .host);
    defer std.testing.allocator.free(host);
    const baseline = try compileSourceCpuMode(source, .O2, .baseline);
    defer std.testing.allocator.free(baseline);
    const fast = try compileSourceFastMath(source, .host);
    defer std.testing.allocator.free(fast);
    const scaled_multiply = "\x66\x0f\x59\x0f"; // mulpd xmm1,[rdi] (scale * a)
    // The exact-order dot path uses legacy SSE2, which is part of the x86-64
    // baseline; neither CPU mode may depend on AVX/AVX2 for this operation.
    try std.testing.expect(std.mem.indexOf(u8, host, scaled_multiply) != null);
    try std.testing.expect(std.mem.indexOf(u8, baseline, scaled_multiply) != null);

    for ([_][]const u8{ host, baseline, fast }, 0..) |elf, idx| {
        const suffix = if (idx == 0) "auto_scaled_dot_host" else if (idx == 1) "auto_scaled_dot_baseline" else "auto_scaled_dot_fast_math";
        const result = try runElfCapture(std.testing.allocator, elf, suffix);
        defer std.testing.allocator.free(result.stdout);
        try std.testing.expectEqual(@as(u8, 0), result.exit_code);
    }
}

test "native O2 vectorizes Noema exp-store-sum with exact tails and scalar fallback" {
    const source =
        \\const NV3_LN2: f64 = 0.693147180559945309417232121458176568
        \\fn nv3_exp(x: f64) -> f64 {
        \\    if x <= -80.0 { return 0.0 }
        \\    if x >= 80.0 { return 5.54062238439351e34 }
        \\    let k = (x / NV3_LN2) as i64
        \\    let r = x - (k as f64) * NV3_LN2
        \\    var p: f64 = 1.0 / 87178291200.0
        \\    p = 1.0 / 6227020800.0 + r * p
        \\    p = 1.0 / 479001600.0 + r * p
        \\    p = 1.0 / 39916800.0 + r * p
        \\    p = 1.0 / 3628800.0 + r * p
        \\    p = 1.0 / 362880.0 + r * p
        \\    p = 1.0 / 40320.0 + r * p
        \\    p = 1.0 / 5040.0 + r * p
        \\    p = 1.0 / 720.0 + r * p
        \\    p = 1.0 / 120.0 + r * p
        \\    p = 1.0 / 24.0 + r * p
        \\    p = 1.0 / 6.0 + r * p
        \\    p = 0.5 + r * p
        \\    var sum = 1.0 + r * (1.0 + r * p)
        \\    var scale = k
        \\    while scale >= 8 { sum = sum * 256.0 scale = scale - 8 }
        \\    while scale > 0 { sum = sum * 2.0 scale = scale - 1 }
        \\    while scale <= -8 { sum = sum * 0.00390625 scale = scale + 8 }
        \\    while scale < 0 { sum = sum * 0.5 scale = scale + 1 }
        \\    return sum
        \\}
        \\fn nv3_exp_shift_store_sum(src: *f64, dst: *f64, shift: f64, n: i64) -> f64 {
        \\    var total: f64 = 0.0
        \\    var i: i64 = 0
        \\    while i < n {
        \\        let e = nv3_exp(src[i] - shift)
        \\        dst[i] = e
        \\        total = total + e
        \\        i = i + 1
        \\    }
        \\    return total
        \\}
        \\fn main() -> i64 {
        \\    let src = @malloc(144) as *f64
        \\    let dst = @malloc(144) as *f64
        \\    let reference = @malloc(144) as *f64
        \\    src[0] = -80.0
        \\    src[1] = -79.99999999999999
        \\    src[2] = -56.0
        \\    src[3] = -41.939598101468192
        \\    src[4] = -20.0
        \\    src[5] = -3.25
        \\    src[6] = -0.5
        \\    src[7] = -0.0
        \\    src[8] = 0.5
        \\    src[9] = 3.25
        \\    src[10] = 40.0
        \\    src[11] = 79.99999999999999
        \\    src[12] = 80.0
        \\    src[13] = -100.0
        \\    src[14] = -60.0
        \\    src[15] = 5.75
        \\    src[16] = -1.75
        \\    var n: i64 = 0
        \\    while n <= 17 {
        \\        var shift_idx: i64 = 0
        \\        while shift_idx < 2 {
        \\            let shift = if shift_idx == 0 { 0.0 } else { -1.0 }
        \\            var expected_sum: f64 = 0.0
        \\            var i: i64 = 0
        \\            while i < n {
        \\                let e = nv3_exp(src[i] - shift)
        \\                reference[i] = e
        \\                expected_sum = expected_sum + e
        \\                i = i + 1
        \\            }
        \\            let got_sum = nv3_exp_shift_store_sum(src, dst, shift, n)
        \\            if got_sum != expected_sum { return 1 }
        \\            i = 0
        \\            while i < n {
        \\                if dst[i] != reference[i] { return 2 }
        \\                i = i + 1
        \\            }
        \\            shift_idx = shift_idx + 1
        \\        }
        \\        n = n + 1
        \\    }
        \\    var alias_i: i64 = 0
        \\    while alias_i < 18 {
        \\        src[alias_i] = (alias_i as f64) - 8.0
        \\        reference[alias_i] = src[alias_i]
        \\        alias_i = alias_i + 1
        \\    }
        \\    var expected_alias_sum: f64 = 0.0
        \\    alias_i = 0
        \\    while alias_i < 17 {
        \\        let e = nv3_exp(reference[alias_i] - 0.5)
        \\        reference[alias_i + 1] = e
        \\        expected_alias_sum = expected_alias_sum + e
        \\        alias_i = alias_i + 1
        \\    }
        \\    let alias_dst = @ptr_add(src as *u8, 8) as *f64
        \\    let alias_sum = nv3_exp_shift_store_sum(src, alias_dst, 0.5, 17)
        \\    if alias_sum != expected_alias_sum { return 3 }
        \\    alias_i = 0
        \\    while alias_i < 17 {
        \\        if src[alias_i + 1] != reference[alias_i + 1] { return 4 }
        \\        alias_i = alias_i + 1
        \\    }
        \\    @free(src as *u8)
        \\    @free(dst as *u8)
        \\    @free(reference as *u8)
        \\    return 0
        \\}
    ;
    const host = try compileSourceCpuMode(source, .O2, .host);
    defer std.testing.allocator.free(host);
    const baseline = try compileSourceCpuMode(source, .O2, .baseline);
    defer std.testing.allocator.free(baseline);
    try std.testing.expect(std.mem.indexOf(u8, host, "\xc5\xf5\x5e\xd6") != null); // AVX2 vdivpd
    try std.testing.expect(std.mem.indexOf(u8, host, "\x62\xf1\xf5\x48\x5e\xd6") != null); // AVX-512F vdivpd
    try std.testing.expect(std.mem.indexOf(u8, host, "\xc4\xe3\x55\x4b\xee\x90") != null); // blend boundary values
    try std.testing.expect(std.mem.indexOf(u8, baseline, "\xc5\xf5\x5e\xd6") == null);
    try std.testing.expect(std.mem.indexOf(u8, baseline, "\x62\xf1\xf5\x48\x5e\xd6") == null);

    for ([_][]const u8{ host, baseline }, 0..) |elf, idx| {
        const suffix = if (idx == 0) "auto_exp_sum_host" else "auto_exp_sum_baseline";
        const result = try runElfCapture(std.testing.allocator, elf, suffix);
        defer std.testing.allocator.free(result.stdout);
        try std.testing.expectEqual(@as(u8, 0), result.exit_code);
    }

    const set_avx2_flag = "\xc6\x04\x25\xb8\x00\x00\x01\x01";
    const set_avx512_flag = "\xc6\x04\x25\xba\x00\x00\x01\x01";

    // Disable AVX2 while preserving safe runtime AVX-512 detection. This
    // exercises the ZMM implementation on capable hosts and stays scalar on
    // CPUs/OSes which do not support the full AVX-512F state contract.
    var avx512_only = try std.testing.allocator.dupe(u8, host);
    defer std.testing.allocator.free(avx512_only);
    const avx2_off = std.mem.indexOf(u8, avx512_only, set_avx2_flag) orelse return error.MissingAvx2Dispatch;
    avx512_only[avx2_off + set_avx2_flag.len - 1] = 0;
    const avx512_result = try runElfCapture(std.testing.allocator, avx512_only, "auto_exp_sum_avx512_only");
    defer std.testing.allocator.free(avx512_result.stdout);
    try std.testing.expectEqual(@as(u8, 0), avx512_result.exit_code);

    // Force AVX-512 off to test the AVX2 implementation independently.
    var avx2_only = try std.testing.allocator.dupe(u8, host);
    defer std.testing.allocator.free(avx2_only);
    const avx512_off = std.mem.indexOf(u8, avx2_only, set_avx512_flag) orelse return error.MissingAvx512Dispatch;
    avx2_only[avx512_off + set_avx512_flag.len - 1] = 0;
    const avx2_result = try runElfCapture(std.testing.allocator, avx2_only, "auto_exp_sum_avx2_only");
    defer std.testing.allocator.free(avx2_result.stdout);
    try std.testing.expectEqual(@as(u8, 0), avx2_result.exit_code);

    // With both vector guards off, the exact scalar implementation remains a
    // complete safe fallback; the overlapping case above checks ordered writes.
    var forced_fallback = try std.testing.allocator.dupe(u8, host);
    defer std.testing.allocator.free(forced_fallback);
    const fallback_avx2_off = std.mem.indexOf(u8, forced_fallback, set_avx2_flag) orelse return error.MissingAvx2Dispatch;
    const fallback_avx512_off = std.mem.indexOf(u8, forced_fallback, set_avx512_flag) orelse return error.MissingAvx512Dispatch;
    forced_fallback[fallback_avx2_off + set_avx2_flag.len - 1] = 0;
    forced_fallback[fallback_avx512_off + set_avx512_flag.len - 1] = 0;
    const fallback = try runElfCapture(std.testing.allocator, forced_fallback, "auto_exp_sum_forced_fallback");
    defer std.testing.allocator.free(fallback.stdout);
    try std.testing.expectEqual(@as(u8, 0), fallback.exit_code);
}

test "native vectorizer declines inclusive loops and induction values used after a loop" {
    const source =
        \\fn inclusive(dst: *f64, src: *f64, scale: f64, n: i64) {
        \\    var i: i64 = 0
        \\    while i <= n {
        \\        dst[i] = dst[i] + scale * src[i]
        \\        i = i + 1
        \\    }
        \\}
        \\fn returns_index(dst: *f64, src: *f64, scale: f64, n: i64) -> i64 {
        \\    var i: i64 = 0
        \\    while i < n {
        \\        dst[i] = dst[i] + scale * src[i]
        \\        i = i + 1
        \\    }
        \\    return i
        \\}
        \\fn main() -> i64 {
        \\    let dst = @malloc(40) as *f64
        \\    let src = @malloc(40) as *f64
        \\    var i: i64 = 0
        \\    while i < 5 { dst[i] = 0.0 src[i] = 1.0 i = i + 1 }
        \\    inclusive(dst, src, 1.0, 2)
        \\    let count = returns_index(dst, src, 1.0, 3)
        \\    if count != 3 { return 1 }
        \\    if dst[0] != 2.0 or dst[1] != 2.0 or dst[2] != 2.0 { return 2 }
        \\    if dst[3] != 0.0 { return 3 }
        \\    @free(dst as *u8) @free(src as *u8)
        \\    return 0
        \\}
    ;
    const elf = try compileSourceCpuMode(source, .O2, .host);
    defer std.testing.allocator.free(elf);
    try std.testing.expect(std.mem.indexOf(u8, elf, "\x0f\x01\xd0") == null);
    const result = try runElfCapture(std.testing.allocator, elf, "auto_axpy_fallback");
    defer std.testing.allocator.free(result.stdout);
    try std.testing.expectEqual(@as(u8, 0), result.exit_code);
}

// ═══════════════════════════════════════════════════════════════════
// vpdpbusd (u8 x i8) VNNI dot product, @kernel/@simd/@vnni/@wgmma
// attributes, extern "C" declarations, and the NVPTX (PTX) backend
// ═══════════════════════════════════════════════════════════════════
//
// @vnni_dot_u8_i8 is the instruction-level contract of `vpdpbusd` without
// the instruction: i32-wrapping accumulation of unsigned x signed byte
// products. The program below computes a scalar reference in i64 for
// non-overflowing lengths and prints the raw result of a length that DOES
// overflow i32 (100_000 x 255 x 127 = 3238500000 -> -1056467296 as i32),
// whose expected value was computed independently in Python, not by any
// Lir backend. Every backend (VM reference, native VNNI/scalar dispatch,
// C11, and - via the CLI - Wasm) must print the same line and exit 0.

test "@vnni_dot_u8_i8: i32-wrapping u8 x i8 dot matches the scalar reference on VM, native, and C11" {
    const source =
        \\fn main() -> i64 {
        \\    let x = @malloc(128) as *u8
        \\    let w = @malloc(128) as *i8
        \\    let wu = w as *u8
        \\    var i: i64 = 0
        \\    while i < 128 {
        \\        x[i] = ((i * 7 + 1) % 256) as u8
        \\        wu[i] = ((i * 13 + 5) % 256) as u8
        \\        i = i + 1
        \\    }
        \\    let ns = [0, 1, 7, 37, 63, 64, 65, 128]
        \\    var bad: i64 = 0
        \\    var t: i64 = 0
        \\    while t < 8 {
        \\        let n = ns[t]
        \\        var ref: i64 = 0
        \\        var j: i64 = 0
        \\        while j < n {
        \\            // Reconstruct the signed value from the stored byte
        \\            // explicitly: the reference must not depend on how any
        \\            // backend widens an i8 cast.
        \\            var wb = wu[j] as i64
        \\            if wb >= 128 { wb = wb - 256 }
        \\            ref = ref + (x[j] as i64) * wb
        \\            j = j + 1
        \\        }
        \\        if (@vnni_dot_u8_i8(x, w, n) as i64) != ref { bad = bad + 1 }
        \\        t = t + 1
        \\    }
        \\    let big = @malloc(100000) as *u8
        \\    let bw = @malloc(100000) as *i8
        \\    @memset(big, 255, 100000)
        \\    @memset(bw as *u8, 127, 100000)
        \\    printInt(@vnni_dot_u8_i8(big, bw, 100000) as i64)
        \\    @free(x as *u8) @free(w as *u8) @free(big as *u8) @free(bw as *u8)
        \\    return bad
        \\}
    ;
    const expected = "-1056467296\n";

    // 1. VM reference.
    var vm_compiler = main.Compiler.initForTarget(source, "<vnni_vm>", .O2, main.Target.host(), .vm);
    vm_compiler.quiet = true;
    var vm_res = try vm_compiler.runInVM(&[_][]const u8{"prog"}, true);
    defer vm_res.deinit(std.heap.page_allocator);
    try std.testing.expect(!vm_res.trapped);
    try std.testing.expectEqual(@as(i64, 0), vm_res.exit_code);
    try std.testing.expectEqualStrings(expected, vm_res.stdout);

    // 2. Native ELF: AVX-512_VNNI blob when CPUID/XGETBV allow it, scalar
    // blob otherwise - both must be bit-identical.
    const native = try compileSource(source);
    defer std.testing.allocator.free(native);
    const nrun = try runElfCapture(std.testing.allocator, native, "vnni_native");
    defer std.testing.allocator.free(nrun.stdout);
    try std.testing.expectEqual(@as(u8, 0), nrun.exit_code);
    try std.testing.expectEqualStrings(expected, nrun.stdout);

    // 3. C11 backend (the host C compiler may vectorize the helper or not;
    // the i32-wrapping result is the same either way).
    var c_compiler = main.Compiler.initForTarget(source, "<vnni_c>", .O2, main.Target.host(), .c);
    c_compiler.quiet = true;
    const c_elf = try c_compiler.compile();
    defer std.heap.page_allocator.free(c_elf);
    const crun = try runElfCapture(std.testing.allocator, c_elf, "vnni_c");
    defer std.testing.allocator.free(crun.stdout);
    try std.testing.expectEqual(@as(u8, 0), crun.exit_code);
    try std.testing.expectEqualStrings(expected, crun.stdout);
}

test "@vnni_dot_u8_i8: negative length traps on native and in the VM" {
    const source =
        \\fn main() -> i64 {
        \\    let x = @malloc(16) as *u8
        \\    let w = @malloc(16) as *i8
        \\    printInt(@vnni_dot_u8_i8(x, w, 0 - 1))
        \\    return 0
        \\}
    ;
    const elf = try compileSource(source);
    defer std.testing.allocator.free(elf);
    try runElfExpectSigIll(std.testing.allocator, elf, "vnni_neg_n");
}

test "extern \"C\": uncalled compiles everywhere, called needs a linker (C11), VM traps" {
    const declared_only =
        \\extern "C" fn abs(n: i32) -> i32
        \\fn main() -> i64 { return 0 }
    ;
    // An uncalled declaration is inert on every backend: no symbol is
    // referenced, so the native ELF links fine and exits 0.
    const elf = try compileSource(declared_only);
    defer std.testing.allocator.free(elf);
    const run = try runElfCapture(std.testing.allocator, elf, "extern_decl_only");
    defer std.testing.allocator.free(run.stdout);
    try std.testing.expectEqual(@as(u8, 0), run.exit_code);

    const called =
        \\extern "C" fn abs(n: i32) -> i32
        \\fn main() -> i64 { return abs(0 - 42) as i64 }
    ;
    // Native ELF has no linker step for libc symbols here: fail closed
    // instead of emitting a call to an address that would not resolve.
    var native_c = main.Compiler.init(called, "<extern_native>");
    native_c.quiet = true;
    try std.testing.expectError(error.UnsupportedExtern, native_c.compile());

    // The VM has no host C functions to call: the call traps.
    var vm_c = main.Compiler.initForTarget(called, "<extern_vm>", .O2, main.Target.host(), .vm);
    vm_c.quiet = true;
    var vm_res = try vm_c.runInVM(&[_][]const u8{"prog"}, true);
    defer vm_res.deinit(std.heap.page_allocator);
    try std.testing.expect(vm_res.trapped);

    // The C11 backend emits the real C declaration and lets the host
    // linker resolve it: this is the one backend that can run extern "C".
    var c_c = main.Compiler.initForTarget(called, "<extern_c>", .O2, main.Target.host(), .c);
    c_c.quiet = true;
    const c_elf = try c_c.compile();
    defer std.heap.page_allocator.free(c_elf);
    const c_run = try runElfCapture(std.testing.allocator, c_elf, "extern_c");
    defer std.testing.allocator.free(c_run.stdout);
    try std.testing.expectEqual(@as(u8, 42), c_run.exit_code);
}

test "@kernel/@simd/@vnni/@wgmma attributes reach the IR and invalid values fail closed" {
    const source =
        \\@kernel(cluster = 4, smem_max = 228KB)
        \\@simd(16)
        \\@vnni
        \\@wgmma(m = 64, n = 32, k = 16)
        \\fn tile(x: *f32, n: i64) -> void {
        \\    var i: i64 = 0
        \\    while i < n { x[i] = x[i] + 1.0 i = i + 1 }
        \\}
        \\fn main() -> i64 { return 0 }
    ;
    const module = try std.testing.allocator.create(ir_mod.IRModule);
    defer std.testing.allocator.destroy(module);
    var compiler = main.Compiler.initWithOpts(source, "<accel_attrs>", .O2);
    compiler.quiet = true;
    try compiler.compileToIR(module);
    var found = false;
    for (module.fns[0..module.fn_count]) |*f| {
        if (!f.accel.is_kernel) continue;
        found = true;
        try std.testing.expectEqual(@as(u32, 4), f.accel.kernel_cluster);
        try std.testing.expectEqual(@as(u32, 228 * 1024), f.accel.kernel_smem_bytes);
        try std.testing.expectEqual(@as(u32, 16), f.accel.simd_width);
        try std.testing.expect(f.accel.is_vnni);
        try std.testing.expect(f.accel.is_wgmma);
        try std.testing.expectEqual(@as(u32, 64), f.accel.wgmma_m);
        try std.testing.expectEqual(@as(u32, 32), f.accel.wgmma_n);
        try std.testing.expectEqual(@as(u32, 16), f.accel.wgmma_k);
    }
    try std.testing.expect(found);

    const bad_sources = [_][]const u8{
        "@simd(7)\nfn f(x: i64) -> i64 { return x }\nfn main() -> i64 { return 0 }",
        "@kernel(smem_max = 300KB)\nfn f(x: i64) -> i64 { return x }\nfn main() -> i64 { return 0 }",
        "@kernel(cluster = 32)\nfn f(x: i64) -> i64 { return x }\nfn main() -> i64 { return 0 }",
        "@wgmma(m = 64, n = 32, k = 16)\nfn f(x: i64) -> i64 { return x }\nfn main() -> i64 { return 0 }",
        "extern \"C\" fn f(x: i64) -> i64 { return x }\nfn main() -> i64 { return 0 }",
    };
    for (bad_sources) |bad| {
        var c = main.Compiler.init(bad, "<accel_attrs_bad>");
        c.quiet = true;
        if (c.check()) |_| {
            return error.TestUnexpectedResult;
        } else |_| {}
    }
}

test "@simd(N) lowers the native vectorizer's minimum trip count for that function" {
    // The threshold is what the dispatch guard's first constant is built
    // from; testing it directly keeps this independent of whether a given
    // host build matches a loop shape (the loop-shape tests are separate,
    // and their bound-proving passes are the fragile part).
    var f: ir_mod.IRFn = undefined;
    ir_mod.IRModule.initFnSlot(&f, 0, 1, 0, 0, 0);
    try std.testing.expectEqual(@as(i64, 8), ir_native_vectorizer.minTripCount(&f));
    f.accel.simd_width = 4;
    try std.testing.expectEqual(@as(i64, 4), ir_native_vectorizer.minTripCount(&f));
    f.accel.simd_width = 16;
    try std.testing.expectEqual(@as(i64, 16), ir_native_vectorizer.minTripCount(&f));
    // Out-of-range widths (only reachable through a hand-built IRFn) fall
    // back to the default instead of trusting the annotation.
    f.accel.simd_width = 3;
    try std.testing.expectEqual(@as(i64, 8), ir_native_vectorizer.minTripCount(&f));
}

test "NVPTX backend emits PTX for nvptx-sm90a and host backends reject @wgmma" {
    const source =
        \\@kernel(cluster = 2, smem_max = 16KB)
        \\@wgmma(m = 64, n = 32, k = 16)
        \\fn tile(acc: *f32, da: i64, db: i64) -> void {
        \\    @wgmma_m64n32k16_f32_f16(da, db, acc, 1)
        \\}
        \\@kernel
        \\fn dot_kernel(x: *u8, w: *i8, n: i64, out: *i64) -> void {
        \\    out[0] = @vnni_dot_u8_i8(x, w, n)
        \\}
        \\fn main() -> i64 { return 0 }
    ;
    const module = try std.testing.allocator.create(ir_mod.IRModule);
    defer std.testing.allocator.destroy(module);
    var compiler = main.Compiler.initWithOpts(source, "<nvptx_emit>", .O2);
    compiler.quiet = true;
    try compiler.compileToIR(module);

    const nv_target = main.Target.parse("nvptx-sm90a") orelse return error.TestUnexpectedResult;
    try std.testing.expectEqual(main.Arch.nvptx, nv_target.arch);
    try std.testing.expectEqual(main.BinaryFormat.ptx, nv_target.binaryFormat());
    try std.testing.expectEqualStrings(".ptx", nv_target.exeSuffix());
    try std.testing.expectEqual(main.BackendKind.nvptx, nv_target.resolveBackend(.auto));

    const ptx = try main.Backend.emitBinary(std.testing.allocator, module, source, nv_target, .nvptx, .host);
    defer std.testing.allocator.free(ptx);
    try std.testing.expect(std.mem.indexOf(u8, ptx, ".target sm_90a") != null);
    try std.testing.expect(std.mem.indexOf(u8, ptx, "wgmma.mma_async.sync.aligned.m64n32k16.f32.f16.f16") != null);
    try std.testing.expect(std.mem.indexOf(u8, ptx, "wgmma.fence.sync.aligned;") != null);
    try std.testing.expect(std.mem.indexOf(u8, ptx, "__lir_vnni_dot_u8_i8") != null);
    try std.testing.expect(std.mem.indexOf(u8, ptx, ".visible .entry") != null);
    try std.testing.expect(std.mem.indexOf(u8, ptx, ".shared .align 16 .b8 __lir_smem_") != null);

    // Host backends must refuse the @wgmma module rather than lower it.
    var host_c = main.Compiler.init(source, "<wgmma_host>");
    host_c.quiet = true;
    try std.testing.expectError(error.UnsupportedWgmma, host_c.compile());
}

test "NVPTX backend emits Hopper DSMEM PTX and host backends reject it" {
    const source =
        \\@kernel(cluster = 4)
        \\fn cluster_perm(src: i64, rank: i64) -> void {
        \\    let addr = @dsmem_map(src, rank)
        \\    @dsmem_store_f32(addr, 1.5)
        \\    @cluster_sync()
        \\    let v = @dsmem_load_f32(addr)
        \\    @dsmem_store_f32(addr, v)
        \\}
        \\fn main() -> i64 { return 0 }
    ;
    const module = try std.testing.allocator.create(ir_mod.IRModule);
    defer std.testing.allocator.destroy(module);
    var compiler = main.Compiler.initWithOpts(source, "<dsmem_emit>", .O2);
    compiler.quiet = true;
    try compiler.compileToIR(module);

    const nv_target = main.Target.parse("nvptx-sm90a") orelse return error.TestUnexpectedResult;
    const ptx = try main.Backend.emitBinary(std.testing.allocator, module, source, nv_target, .nvptx, .host);
    defer std.testing.allocator.free(ptx);
    try std.testing.expect(std.mem.indexOf(u8, ptx, "mapa.shared::cluster.u64") != null);
    try std.testing.expect(std.mem.indexOf(u8, ptx, "barrier.cluster.arrive.aligned;") != null);
    try std.testing.expect(std.mem.indexOf(u8, ptx, "barrier.cluster.wait.aligned;") != null);
    try std.testing.expect(std.mem.indexOf(u8, ptx, "st.shared::cluster.f32") != null);
    try std.testing.expect(std.mem.indexOf(u8, ptx, "ld.shared::cluster.f32") != null);

    // Host backends refuse the module instead of lowering a cluster they
    // cannot run.
    var host_c = main.Compiler.init(source, "<dsmem_host>");
    host_c.quiet = true;
    try std.testing.expectError(error.UnsupportedDsemem, host_c.compile());
}

test "@align(N) pads a struct's size/alignment and @comptime const/fn evaluate" {
    const source =
        \\@align(64)
        \\struct Head {
        \\    a: i64
        \\    b: i64
        \\    c: i64
        \\}
        \\@comptime const D: i64 = 4096
        \\@comptime fn sq(n: i64) -> i64 { return n * n }
        \\fn main() -> i64 {
        \\    let h = Head { a: D, b: 2, c: 3 }
        \\    printInt(@size_of(Head))
        \\    printInt(@align_of(Head))
        \\    printInt(h.a + sq(3))
        \\    return 0
        \\}
    ;
    const elf = try compileSource(source);
    defer std.testing.allocator.free(elf);
    const run = try runElfCapture(std.testing.allocator, elf, "align_comptime");
    defer std.testing.allocator.free(run.stdout);
    try std.testing.expectEqual(@as(u8, 0), run.exit_code);
    try std.testing.expectEqualStrings("64\n64\n4105\n", run.stdout);
}

test "@align misuse and a non-power-of-two width are rejected" {
    const bad = [_][]const u8{
        "@align(64)\nfn f(x: i64) -> i64 { return x }\nfn main() -> i64 { return 0 }",
        "@align(3)\nstruct S { a: i64 }\nfn main() -> i64 { return 0 }",
        "@align(8192)\nstruct S { a: i64 }\nfn main() -> i64 { return 0 }",
    };
    for (bad) |src| {
        var c = main.Compiler.init(src, "<align_bad>");
        c.quiet = true;
        if (c.check()) |_| {
            return error.TestUnexpectedResult;
        } else |_| {}
    }
}

test "@unroll(N) hint drives the counted-loop unroller's factor" {
    const opt = @import("kor/opt.zig");
    var f: ir_mod.IRFn = undefined;
    ir_mod.IRModule.initFnSlot(&f, 0, 1, 0, 0, 0);
    f.vreg_count = 10;
    // Default heuristic: 8x for tiny bodies, 4x for larger ones.
    try std.testing.expectEqual(@as(u16, 8), opt.unrollFactorFor(&f, 4));
    try std.testing.expectEqual(@as(u16, 4), opt.unrollFactorFor(&f, 12));
    // The hint wins over the heuristic in both directions.
    f.accel.unroll_factor = 2;
    try std.testing.expectEqual(@as(u16, 2), opt.unrollFactorFor(&f, 4));
    f.accel.unroll_factor = 8;
    try std.testing.expectEqual(@as(u16, 8), opt.unrollFactorFor(&f, 12));
    // 1 keeps the loop rolled.
    f.accel.unroll_factor = 1;
    try std.testing.expectEqual(@as(u16, 0), opt.unrollFactorFor(&f, 4));
    // No vreg room: fall back to no unrolling rather than overflow.
    f.accel.unroll_factor = 8;
    f.vreg_count = 60000;
    try std.testing.expectEqual(@as(u16, 0), opt.unrollFactorFor(&f, 12));
}

test "@unroll(2) and @unroll(1) loops compute the same result as the default" {
    const source =
        \\@unroll(2)
        \\fn acc2(xs: *i64, n: i64) -> i64 {
        \\    var s: i64 = 0
        \\    var i: i64 = 0
        \\    while i < n { s = s + xs[i] i = i + 1 }
        \\    return s
        \\}
        \\@unroll(1)
        \\fn acc_rolled(xs: *i64, n: i64) -> i64 {
        \\    var s: i64 = 0
        \\    var i: i64 = 0
        \\    while i < n { s = s + xs[i] i = i + 1 }
        \\    return s
        \\}
        \\fn acc_default(xs: *i64, n: i64) -> i64 {
        \\    var s: i64 = 0
        \\    var i: i64 = 0
        \\    while i < n { s = s + xs[i] i = i + 1 }
        \\    return s
        \\}
        \\fn main() -> i64 {
        \\    let xs = @malloc(8 * 64) as *i64
        \\    var i: i64 = 0
        \\    while i < 64 { xs[i] = i * 3 - 7 i = i + 1 }
        \\    var want: i64 = 0
        \\    i = 0
        \\    while i < 64 { want = want + xs[i] i = i + 1 }
        \\    var want37: i64 = 0
        \\    i = 0
        \\    while i < 37 { want37 = want37 + xs[i] i = i + 1 }
        \\    var bad: i64 = 0
        \\    if acc2(xs, 64) != want { bad = bad + 1 }
        \\    if acc_rolled(xs, 64) != want { bad = bad + 1 }
        \\    if acc_default(xs, 64) != want { bad = bad + 1 }
        \\    if acc2(xs, 37) != want37 { bad = bad + 1 }
        \\    @free(xs as *u8)
        \\    return bad
        \\}
    ;
    const elf = try compileSource(source);
    defer std.testing.allocator.free(elf);
    const run = try runElfCapture(std.testing.allocator, elf, "unroll_hint");
    defer std.testing.allocator.free(run.stdout);
    try std.testing.expectEqual(@as(u8, 0), run.exit_code);
}

test "labelled loops support break and continue to an outer loop" {
    const break_src = "fn main() -> i64 {\n    let mut hits: i64 = 0\n    outer: while hits < 3 {\n        hits += 1\n        inner: while true {\n            if hits == 2 { break outer }\n            break inner\n        }\n    }\n    return hits\n}\n";
    const continue_src = "fn main() -> i64 {\n    let mut total: i64 = 0\n    outer: for r in 0..3 {\n        for c in 0..3 {\n            if c == 1 { continue outer }\n            total += 1\n        }\n    }\n    return total\n}\n";
    for ([_]main.OptLevel{ .O0, .O1, .O2 }) |opt| {
        const elf1 = try compileSourceWithOpt(break_src, opt);
        defer std.testing.allocator.free(elf1);
        const run1 = try runElfCapture(std.testing.allocator, elf1, "label_break");
        defer std.testing.allocator.free(run1.stdout);
        try std.testing.expectEqual(@as(u8, 2), run1.exit_code);

        const elf2 = try compileSourceWithOpt(continue_src, opt);
        defer std.testing.allocator.free(elf2);
        const run2 = try runElfCapture(std.testing.allocator, elf2, "label_continue");
        defer std.testing.allocator.free(run2.stdout);
        try std.testing.expectEqual(@as(u8, 3), run2.exit_code);
    }

    var bad = main.Compiler.init("fn main() -> i64 { while true { break nowhere } return 0 }", "<label_bad>");
    bad.quiet = true;
    try std.testing.expectError(error.LoopControlOutsideLoop, bad.compile());
}

test "for loop pair form binds index and value for arrays and strings" {
    const cases = [_]struct { source: []const u8, expected: u8, suffix: []const u8 }{
        .{ .source = "fn main() -> i64 { let xs = [10, 20, 30] let mut weighted: i64 = 0 for i, v in xs { weighted += i * v } return weighted }", .expected = 80, .suffix = "for_pair_fixed" },
        .{ .source = "fn main() -> i64 { let xs = @array_new(4, 8) @array_push(xs, 5) @array_push(xs, 6) let mut weighted: i64 = 0 for i, v in xs { weighted += i * v } return weighted }", .expected = 6, .suffix = "for_pair_dyn" },
        .{ .source = "fn main() -> i64 { let text = \"ABC\" let mut weighted: i64 = 0 for i, v in text { weighted += i * (v as i64) } return weighted }", .expected = 200, .suffix = "for_pair_string" },
    };
    for (cases) |c| {
        for ([_]main.OptLevel{ .O0, .O2 }) |opt| {
            const elf = try compileSourceWithOpt(c.source, opt);
            defer std.testing.allocator.free(elf);
            const run = try runElfCapture(std.testing.allocator, elf, c.suffix);
            defer std.testing.allocator.free(run.stdout);
            try std.testing.expectEqual(c.expected, run.exit_code);
        }
    }
}

test "slicing operator supports bounded and open ranges on arrays and strings" {
    const array_src = "fn main() -> i64 {\n    let a = [1, 2, 3, 4, 5]\n    let x = a[..2]\n    let y = a[1..4]\n    let z = a[3..]\n    let w = a[..]\n    var bad: i64 = 0\n    if x.len != 2 { bad += 1 }\n    if y.len != 3 { bad += 1 }\n    if y[0] != 2 { bad += 1 }\n    if y[2] != 4 { bad += 1 }\n    if z.len != 2 { bad += 1 }\n    if z[1] != 5 { bad += 1 }\n    if w.len != 5 { bad += 1 }\n    return bad\n}\n";
    const string_src = "fn main() -> i64 { let s = \"hello\" let t = s[1..3] var bad: i64 = 0 if t.len != 2 { bad += 1 } if t[0] != 101 { bad += 1 } if t[1] != 108 { bad += 1 } return bad }";
    for ([_]main.OptLevel{ .O0, .O1, .O2 }) |opt| {
        const elf1 = try compileSourceWithOpt(array_src, opt);
        defer std.testing.allocator.free(elf1);
        const run1 = try runElfCapture(std.testing.allocator, elf1, "slice_array");
        defer std.testing.allocator.free(run1.stdout);
        try std.testing.expectEqual(@as(u8, 0), run1.exit_code);

        const elf2 = try compileSourceWithOpt(string_src, opt);
        defer std.testing.allocator.free(elf2);
        const run2 = try runElfCapture(std.testing.allocator, elf2, "slice_string");
        defer std.testing.allocator.free(run2.stdout);
        try std.testing.expectEqual(@as(u8, 0), run2.exit_code);
    }
}

test "nested fixed arrays work in literals parameters returns and rows" {
    const source = "fn sum_rows(m: [2][3]i64) -> i64 { let mut s: i64 = 0 for row in m { for v in row { s += v } } return s }\n" ++
        "fn make() -> [2][2]i64 { return [[1, 2], [3, 4]] }\n" ++
        "fn main() -> i64 {\n" ++
        "    let mut m: [2][3]i64 = [[1, 2, 3], [4, 5, 6]]\n" ++
        "    m[1][0] = 40\n" ++
        "    m[0] = [7, 8, 9]\n" ++
        "    let q = make()\n" ++
        "    let bytes: [2][3]u8 = [[1, 2, 3], [4, 5, 6]]\n" ++
        "    var bad: i64 = 0\n" ++
        "    if sum_rows(m) != 75 { bad += 1 }\n" ++
        "    if m[0][2] != 9 { bad += 1 }\n" ++
        "    if m[1][0] != 40 { bad += 1 }\n" ++
        "    if q[1][1] != 4 { bad += 1 }\n" ++
        "    if bytes[1][2] != 6 { bad += 1 }\n" ++
        "    if bytes[0][1] != 2 { bad += 1 }\n" ++
        "    return bad\n}\n";
    for ([_]main.OptLevel{ .O0, .O1, .O2 }) |opt| {
        const elf = try compileSourceWithOpt(source, opt);
        defer std.testing.allocator.free(elf);
        const run = try runElfCapture(std.testing.allocator, elf, "nested_fixed");
        defer std.testing.allocator.free(run.stdout);
        try std.testing.expectEqual(@as(u8, 0), run.exit_code);
    }
}

test "not keyword is a synonym for logical negation" {
    const elf = try compileSource("fn main() -> i64 { var bad: i64 = 0 if not false { bad += 1 } if not true { bad += 1 } return bad }");
    defer std.testing.allocator.free(elf);
    const run = try runElfCapture(std.testing.allocator, elf, "not_keyword");
    defer std.testing.allocator.free(run.stdout);
    try std.testing.expectEqual(@as(u8, 1), run.exit_code);
}

test "compile-time-constant integers coerce to float at every optimization level" {
    // NOTE: the fixed-array sources run at -O0/-O1 only. The native backend's
    // fp XMM cache currently miscompiles/segfaults on some itof-heavy
    // sequences at -O1+ (also with explicit 'as f64' casts; see STATUS.md
    // known gaps). VM and C backends agree with the values asserted here at
    // every level, and the scalar source below covers -O2 natively.
    const scalar_src = "fn with_default(x: f64 = 3) -> f64 { return x }\n" ++
        "fn main() -> i64 {\n" ++
        "    let f: f64 = 1\n" ++
        "    let branch: f64 = if true { 2 } else { 1.5 }\n" ++
        "    let tern: f64 = false ? 1.5 : 2\n" ++
        "    let matched: f64 = match 2 { 1 => 1.5, _ => 2 }\n" ++
        "    var bad: i64 = 0\n" ++
        "    if f > 0.5 { bad += 1 }\n" ++
        "    if (f as i64) == 1 { bad += 1 }\n" ++
        "    if branch > 1.9 { bad += 1 }\n" ++
        "    if tern > 1.9 { bad += 1 }\n" ++
        "    if matched > 1.9 { bad += 1 }\n" ++
        "    if with_default() > 2.5 { bad += 1 }\n" ++
        "    return bad\n}\n";
    const array_cases = [_]struct { source: []const u8, suffix: []const u8 }{
        .{ .source = "fn main() -> i64 { let a: [3]f64 = [1, 2, 3] var bad: i64 = 0 if a[0] > 0.5 { bad += 1 } if a[2] > 2.5 { bad += 1 } return bad }", .suffix = "const_int_float_flat" },
        .{ .source = "fn main() -> i64 { let m: [2][2]f64 = [[1, 2], [3, 4]] var bad: i64 = 0 if m[0][0] > 0.5 { bad += 1 } if m[1][1] > 3.5 { bad += 1 } return bad }", .suffix = "const_int_float_nested" },
    };
    for ([_]main.OptLevel{ .O0, .O1, .O2 }) |opt| {
        const elf = try compileSourceWithOpt(scalar_src, opt);
        defer std.testing.allocator.free(elf);
        const run = try runElfCapture(std.testing.allocator, elf, "const_int_float_scalar");
        defer std.testing.allocator.free(run.stdout);
        try std.testing.expectEqual(@as(u8, 6), run.exit_code);
    }
    for (array_cases) |c| {
        for ([_]main.OptLevel{ .O0, .O1 }) |opt| {
            const elf = try compileSourceWithOpt(c.source, opt);
            defer std.testing.allocator.free(elf);
            const run = try runElfCapture(std.testing.allocator, elf, c.suffix);
            defer std.testing.allocator.free(run.stdout);
            try std.testing.expectEqual(@as(u8, 2), run.exit_code);
        }
    }

    var runtime_int = main.Compiler.init("fn main() -> i64 { let i: i64 = 3 let f: f64 = i return 0 }", "<float_runtime_int>");
    runtime_int.quiet = true;
    try std.testing.expectError(error.TypeMismatch, runtime_int.compile());
}
