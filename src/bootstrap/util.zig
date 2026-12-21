// ════════════════════════════════════════════════════════════════════════════
// UTILITIES — Cross-platform OS, file I/O, CSPRNG, stdio, string helpers
// Works cleanly on Linux, macOS, Windows, FreeBSD, and WASI without inline asm.
// ════════════════════════════════════════════════════════════════════════════

const std = @import("std");
const builtin = @import("builtin");

pub fn sysGetPid() u64 {
    return switch (builtin.os.tag) {
        .linux => @intCast(@max(@as(i64, @intCast(std.os.linux.getpid())), 0)),
        .windows => @intCast(std.os.windows.GetCurrentProcessId()),
        .macos, .ios, .tvos, .watchos => @intCast(@max((struct {
            extern "c" fn getpid() c_int;
        }).getpid(), 0)),
        .wasi => 1,
        else => if (builtin.link_libc) @intCast(@max(std.c.getpid(), 0)) else 1,
    };
}

pub fn sysGetRandom(buf: []u8) bool {
    std.Io.random(io(), buf);
    return true;
}

pub fn randomU64() u64 {
    var bytes: [8]u8 = undefined;
    std.Io.random(io(), &bytes);
    return std.mem.readInt(u64, &bytes, .little);
}

/// Process-wide synchronous Io for the compiler's console and file I/O.
/// `main` installs the entry point's Io; library and test code that never
/// runs main falls back to the statically initialized single-threaded
/// implementation (no allocator, no worker threads, no concurrency).
var g_io: ?std.Io = null;

pub fn setIo(io_in: std.Io) void {
    g_io = io_in;
}

pub fn io() std.Io {
    if (g_io) |installed| return installed;
    if (builtin.is_test) return testIo();
    return std.Io.Threaded.global_single_threaded.io();
}

var g_test_threaded: std.Io.Threaded = undefined;
var g_test_io: ?std.Io = null;

/// Unit tests never run main(), so nothing installs the entry point's Io.
/// They still spawn the C compiler and run compiled ELFs, which needs an Io
/// with a working allocator: the static `global_single_threaded` instance
/// deliberately has a failing allocator. Lazily initialize a real
/// Threaded implementation backed by the page allocator (untracked by the
/// testing allocator, so a never-deinitialized instance cannot fail a test
/// with a leak report).
fn testIo() std.Io {
    if (g_test_io) |cached| return cached;
    g_test_threaded = std.Io.Threaded.init(std.heap.page_allocator, .{});
    g_test_io = g_test_threaded.io();
    installTestEnviron(g_test_io.?);
    return g_test_io.?;
}

var g_test_environ_map: std.process.Environ.Map = undefined;

/// Tests never run main(), so no environment map is installed; child
/// processes (the C compiler, compiled test binaries) would then be spawned
/// with an empty environment and gcc could not locate its own cc1. On Linux
/// the real environment is readable from /proc/self/environ, so parse it
/// into a map once and install it. Other OSes fall back to no map.
fn installTestEnviron(io_inst: std.Io) void {
    if (g_environ != null) return;
    g_test_environ_map = std.process.Environ.Map.init(std.heap.page_allocator);
    if (builtin.os.tag == .linux) {
        // The Map copies keys and values, so the backing buffer is
        // intentionally leaked (page allocator, not tracked by the testing
        // allocator). The zig test runner may hand the test binary an empty
        // environment; that is not an error, it just leaves the map empty.
        if (std.Io.Dir.cwd().readFileAlloc(io_inst, "/proc/self/environ", std.heap.page_allocator, .limited(1 << 20))) |data| {
            var it = std.mem.splitScalar(u8, data, 0);
            while (it.next()) |entry| {
                if (entry.len == 0) continue;
                const eq = std.mem.indexOfScalar(u8, entry, '=') orelse continue;
                if (eq == 0) continue;
                g_test_environ_map.put(entry[0..eq], entry[eq + 1 ..]) catch {};
            }
        } else |_| {}
    }
    // Child toolchains (cc, ld, objdump) are located through PATH; when the
    // parent has no environment at all, install the conventional default so
    // tests that shell out to the host C compiler behave like a normal shell.
    if (g_test_environ_map.get("PATH") == null) {
        g_test_environ_map.put("PATH", "/usr/local/bin:/usr/bin:/bin") catch {};
    }
    g_environ = &g_test_environ_map;
}

/// Environment map installed by `main` from the process entry point. Code
/// that never runs main (unit tests) sees no environment variables, which
/// is the same behaviour as an empty environment.
var g_environ: ?*const std.process.Environ.Map = null;

pub fn setEnviron(environ: ?*const std.process.Environ.Map) void {
    g_environ = environ;
}

pub fn environRef() ?*const std.process.Environ.Map {
    return g_environ;
}

pub fn getEnv(name: []const u8) ?[]const u8 {
    if (g_environ) |m| return m.get(name);
    return null;
}

pub fn sysUnlink(path: [*:0]const u8) i64 {
    const slice = std.mem.span(path);
    std.Io.Dir.cwd().deleteFile(io(), slice) catch return -1;
    return 0;
}

pub fn sysMkdir(path: [*:0]const u8, mode: u64) i64 {
    _ = mode;
    const slice = std.mem.span(path);
    std.Io.Dir.cwd().createDirPath(io(), slice) catch return -1;
    return 0;
}

pub fn sysExit(code: u64) noreturn {
    std.process.exit(@truncate(code));
}

pub fn getTempDir(buf: []u8) []const u8 {
    inline for (.{ "TMPDIR", "TEMP", "TMP" }) |key| {
        if (getEnvVar(key, buf)) |val| {
            if (val.len > 0) return val;
        }
    }
    if (builtin.os.tag == .windows) {
        const fb = ".";
        @memcpy(buf[0..fb.len], fb);
        return buf[0..fb.len];
    }
    const fb = "/tmp";
    @memcpy(buf[0..fb.len], fb);
    return buf[0..fb.len];
}

pub fn getEnvVar(name: []const u8, buf: []u8) ?[]const u8 {
    const val = getEnv(name) orelse return null;
    if (val.len > buf.len) return null;
    @memcpy(buf[0..val.len], val);
    return buf[0..val.len];
}

pub fn printStr(s: []const u8) void {
    std.Io.File.stdout().writeStreamingAll(io(), s) catch {};
}

pub fn printErr(s: []const u8) void {
    std.Io.File.stderr().writeStreamingAll(io(), s) catch {};
}

pub fn readFile(path: []const u8, buf: []u8) ?usize {
    const file = std.Io.Dir.cwd().openFile(io(), path, .{}) catch return null;
    defer file.close(io());
    const stat = file.stat(io()) catch return null;
    if (stat.size > buf.len) {
        printErr("Error: file too large for buffer (");
        printErrUsize(@intCast(stat.size));
        printErr(" bytes)\n");
        return null;
    }
    const n = file.readStreaming(io(), &.{buf[0..@intCast(stat.size)]}) catch return null;
    return n;
}

pub fn readFileAlloc(allocator: std.mem.Allocator, path: []const u8) ![]u8 {
    return std.Io.Dir.cwd().readFileAlloc(io(), path, allocator, .limited(64 * 1024 * 1024));
}

pub fn writeFile(path: []const u8, data: []const u8) bool {
    const file = std.Io.Dir.cwd().createFile(io(), path, .{ .truncate = true }) catch return false;
    defer file.close(io());
    file.writeStreamingAll(io(), data) catch return false;
    return true;
}

pub fn fileExists(path: []const u8) bool {
    std.Io.Dir.cwd().access(io(), path, .{}) catch return false;
    return true;
}

/// Write data to a temporary sibling file with CSPRNG suffix + exclusive creation,
/// set permissions on POSIX platforms, and atomically rename into place so failed
/// builds never leave partial executables.
pub fn writeFileAtomic(path: []const u8, data: []const u8, mode: u64) bool {
    if (path.len == 0 or path.len >= 960) return false;

    var tmp_buf: [1024]u8 = undefined;
    const tmp_slice = std.fmt.bufPrint(&tmp_buf, "{s}.lir_tmp_{d}_{x}", .{ path, sysGetPid(), randomU64() }) catch return false;

    const create_flags: std.Io.Dir.CreateFileOptions = if (comptime builtin.os.tag == .windows or builtin.os.tag == .wasi)
        .{ .exclusive = true }
    else
        .{ .exclusive = true, .permissions = @fromBackingInt(@intCast(@as(std.posix.mode_t, @intCast(mode & 0o777)))) };

    const file = std.Io.Dir.cwd().createFile(io(), tmp_slice, create_flags) catch return false;
    var ok = false;
    defer if (!ok) {
        std.Io.Dir.cwd().deleteFile(io(), tmp_slice) catch {};
    };

    file.writeStreamingAll(io(), data) catch {
        file.close(io());
        return false;
    };
    file.close(io());

    std.Io.Dir.cwd().rename(tmp_slice, std.Io.Dir.cwd(), path, io()) catch return false;
    ok = true;
    return true;
}

// Fast string equality using std.mem.eql (vectorized / SIMD comparison)
pub fn eql(a: []const u8, b: []const u8) bool {
    return std.mem.eql(u8, a, b);
}

fn formatUsize(val: usize, buf: *[20]u8) []const u8 {
    var v = val;
    var i: usize = 20;
    if (v == 0) {
        i -= 1;
        buf[i] = '0';
    } else {
        while (v > 0 and i > 0) {
            i -= 1;
            buf[i] = @truncate('0' + (v % 10));
            v /= 10;
        }
    }
    return buf[i..20];
}

pub fn printUsize(val: usize) void {
    var buf: [20]u8 = undefined;
    printStr(formatUsize(val, &buf));
}

pub fn printErrUsize(val: usize) void {
    var buf: [20]u8 = undefined;
    printErr(formatUsize(val, &buf));
}

pub fn write16(buf: []u8, val: u16) void {
    buf[0..2].* = .{ @truncate(val), @truncate(val >> 8) };
}

pub fn write32(buf: []u8, val: u32) void {
    buf[0..4].* = .{ @truncate(val), @truncate(val >> 8), @truncate(val >> 16), @truncate(val >> 24) };
}

pub fn write64(buf: []u8, val: u64) void {
    buf[0..8].* = .{ @truncate(val), @truncate(val >> 8), @truncate(val >> 16), @truncate(val >> 24), @truncate(val >> 32), @truncate(val >> 40), @truncate(val >> 48), @truncate(val >> 56) };
}

/// Integer exponentiation modulo 2^64. Negative exponents are not integers.
pub fn powWrapping(base: i64, exponent: i64) ?i64 {
    if (exponent < 0) return null;
    var b = base;
    var e: u64 = @intCast(exponent);
    var result: i64 = 1;
    while (e != 0) : (e >>= 1) {
        if (e & 1 != 0) result *%= b;
        b *%= b;
    }
    return result;
}

/// Computes the Levenshtein edit distance between two strings with case-insensitive comparison.
pub fn levenshteinDistance(a: []const u8, b: []const u8) usize {
    if (a.len == 0) return b.len;
    if (b.len == 0) return a.len;
    if (a.len > 64 or b.len > 64) {
        if (std.mem.startsWith(u8, a, b) or std.mem.startsWith(u8, b, a)) {
            return @max(a.len, b.len) - @min(a.len, b.len);
        }
        return 100;
    }
    var row: [65]usize = undefined;
    for (0..b.len + 1) |j| row[j] = j;

    for (0..a.len) |i| {
        var prev = row[0];
        row[0] = i + 1;
        for (0..b.len) |j| {
            const old_row_j = row[j + 1];
            const cost: usize = if (std.ascii.toLower(a[i]) == std.ascii.toLower(b[j])) 0 else 1;
            const ins = row[j] + 1;
            const del = row[j + 1] + 1;
            const sub = prev + cost;
            row[j + 1] = @min(ins, @min(del, sub));
            prev = old_row_j;
        }
    }
    return row[b.len];
}

/// Finds the closest matching identifier in a candidate list, if within max_dist.
pub fn findSimilarName(name: []const u8, candidates: []const []const u8, max_dist: usize) ?[]const u8 {
    var best_name: ?[]const u8 = null;
    var best_dist: usize = max_dist + 1;
    for (candidates) |cand| {
        if (cand.len == 0 or std.mem.eql(u8, name, cand)) continue;
        const dist = levenshteinDistance(name, cand);
        if (dist <= max_dist and dist < best_dist) {
            best_dist = dist;
            best_name = cand;
        }
    }
    return best_name;
}
