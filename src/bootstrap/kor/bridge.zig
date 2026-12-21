// ════════════════════════════════════════════════════════════════════════════
// PORTABLE C11 BACKEND — Lowers verified IRModule to strict, warning-clean C11
// Supports Linux (x86_64/aarch64/riscv64), macOS (x86_64/aarch64), Windows
// (x86_64/aarch64), FreeBSD, and WASI; includes runtime safety checks (div0,
// shift>=64, null/small ptr traps, canary+zero-on-free heap, arrays, maps,
// POSIX/Win32 threads & channels, sockets, and CFI-safe call_indirect).
// ════════════════════════════════════════════════════════════════════════════

const std = @import("std");
const ir = @import("ir.zig");
const util = @import("../util.zig");
const target_mod = @import("../target.zig");

const IRModule = ir.IRModule;
const IRFn = ir.IRFn;
const IRInst = ir.IRInst;
const IROp = ir.IROp;
const Target = target_mod.Target;

pub const CBackendError = error{
    MissingMain,
    InvalidFunction,
    OutOfMemory,
    CCompilerNotFound,
    CrossCompilerNotFound,
    CCompileFailed,
};

/// C type for one extern parameter/return tag (raw parser.TypeTag ordinal,
/// see ir.Tag). Null means the C11 bridge refuses the signature: aggregate
/// and function types have no single-register C representation here, and
/// inventing one would silently miscompile the call. Pointers map to
/// `void *` (the caller owns the cast) and Lir strings to `const char *`
/// pointing at the data bytes only — no length travels with an extern call.
fn externCType(tag: u8, elem: u8) ?[]const u8 {
    return switch (tag) {
        ir.Tag.none, ir.Tag.i64_t, ir.Tag.isize_t => "int64_t",
        ir.Tag.u64_t, ir.Tag.usize_t => "uint64_t",
        ir.Tag.i8_t => "int8_t",
        ir.Tag.i16_t => "int16_t",
        ir.Tag.i32_t => "int32_t",
        ir.Tag.u8_t => "uint8_t",
        ir.Tag.u16_t => "uint16_t",
        ir.Tag.u32_t => "uint32_t",
        ir.Tag.bool_ => "int",
        ir.Tag.f32_t => "float",
        ir.Tag.f64_t => "double",
        ir.Tag.ptr => switch (elem) {
            ir.Tag.u8_t => "uint8_t *",
            ir.Tag.i8_t => "int8_t *",
            ir.Tag.i16_t => "int16_t *",
            ir.Tag.u16_t => "uint16_t *",
            ir.Tag.i32_t => "int32_t *",
            ir.Tag.u32_t => "uint32_t *",
            ir.Tag.i64_t, ir.Tag.isize_t => "int64_t *",
            ir.Tag.u64_t, ir.Tag.usize_t => "uint64_t *",
            ir.Tag.f32_t => "float *",
            ir.Tag.f64_t => "double *",
            else => "void *",
        },
        ir.Tag.string => "const char *",
        ir.Tag.void_t => "void",
        else => null,
    };
}

/// Conversion from a Lir uint64 vreg (pN) to the C argument type for `tag`.
fn externArgCast(w: anytype, tag: u8, elem: u8, param_idx: u32) !void {
    switch (tag) {
        ir.Tag.f64_t => try w.print("lir_u2d(p{d})", .{param_idx}),
        ir.Tag.f32_t => try w.print("lir_u2f(p{d})", .{param_idx}),
        ir.Tag.bool_ => try w.print("(int)(p{d} != 0)", .{param_idx}),
        ir.Tag.ptr => {
            const ty = externCType(tag, elem) orelse "void *";
            try w.print("({s})(uintptr_t)p{d}", .{ ty, param_idx });
        },
        ir.Tag.string => try w.print("(const char *)(uintptr_t)p{d}", .{param_idx}),
        ir.Tag.u8_t, ir.Tag.u16_t, ir.Tag.u32_t, ir.Tag.u64_t, ir.Tag.usize_t => try w.print("(uint64_t)p{d}", .{param_idx}),
        else => try w.print("(int64_t)p{d}", .{param_idx}),
    }
}

/// Conversion from a C return value in `_r` back to the uint64 vreg bits.
/// Narrow signed types sign-extend so the Lir value matches the declared
/// type exactly; floats go through the bit reinterpretation helpers.
fn externRetCast(w: anytype, tag: u8) !void {
    switch (tag) {
        ir.Tag.f64_t => try w.writeAll("lir_d2u(_r)"),
        ir.Tag.f32_t => try w.writeAll("lir_f2u(_r)"),
        ir.Tag.i8_t => try w.writeAll("(uint64_t)(int64_t)(int8_t)_r"),
        ir.Tag.i16_t => try w.writeAll("(uint64_t)(int64_t)(int16_t)_r"),
        ir.Tag.i32_t => try w.writeAll("(uint64_t)(int64_t)(int32_t)_r"),
        ir.Tag.u8_t => try w.writeAll("(uint64_t)(uint8_t)_r"),
        ir.Tag.u16_t => try w.writeAll("(uint64_t)(uint16_t)_r"),
        ir.Tag.u32_t => try w.writeAll("(uint64_t)(uint32_t)_r"),
        ir.Tag.bool_ => try w.writeAll("(uint64_t)(_r != 0)"),
        ir.Tag.ptr, ir.Tag.string => try w.writeAll("(uint64_t)(uintptr_t)_r"),
        else => try w.writeAll("(uint64_t)_r"),
    }
}

fn scanCapabilities(module: *const IRModule) struct { has_net: bool, has_threads: bool, fn_addr_taken: [ir.MAX_FNS]bool } {
    var has_net = false;
    var has_threads = false;
    var fn_addr_taken: [ir.MAX_FNS]bool = @splat(false);
    for (module.fns[0..module.fn_count]) |*f| {
        for (f.blocks[0..f.block_count]) |*b| {
            for (b.insts[0..b.inst_count]) |inst| {
                if (inst.op == .fn_addr and inst.callee_fn_idx >= 0 and @as(usize, @intCast(inst.callee_fn_idx)) < ir.MAX_FNS) {
                    fn_addr_taken[@intCast(inst.callee_fn_idx)] = true;
                }
                switch (inst.op) {
                    .call_tcp_socket, .call_tcp_listen, .call_tcp_accept, .call_tcp_connect, .call_sock_send, .call_sock_recv => has_net = true,
                    .call_thread_create, .call_thread_join, .call_mutex_create, .call_mutex_lock, .call_mutex_unlock, .call_chan_new, .call_chan_send, .call_chan_recv, .call_chan_close => has_threads = true,
                    else => {},
                }
            }
        }
    }
    return .{ .has_net = has_net, .has_threads = has_threads, .fn_addr_taken = fn_addr_taken };
}

fn emitEdgePhis(w: anytype, f: *const IRFn, from_blk: u16, to_blk: u16) !void {
    const dest_b = &f.blocks[to_blk];
    var phi_n: u16 = 0;
    while (phi_n < dest_b.inst_count and dest_b.insts[phi_n].op == .phi) : (phi_n += 1) {
        const p = dest_b.insts[phi_n];
        var src_v: u16 = 0;
        for (0..p.arg_count) |ai| {
            if (p.phi_blocks[ai] == from_blk) {
                src_v = p.args[ai];
                break;
            }
        }
        try w.print("    uint64_t _pt_{d}_{d} = v{d};\n", .{ to_blk, phi_n, src_v });
    }
    var k: u16 = 0;
    while (k < phi_n) : (k += 1) {
        const p = dest_b.insts[k];
        if (p.dest != 0) try w.print("    v{d} = _pt_{d}_{d};\n", .{ p.dest, to_blk, k });
    }
}

pub fn emitC(alloc: std.mem.Allocator, module: *const IRModule, source: []const u8, target: Target) ![]u8 {
    var aw: std.Io.Writer.Allocating = .init(alloc);
    errdefer aw.deinit();
    const w = &aw.writer;

    const caps = scanCapabilities(module);

    try w.writeAll("/* Generated by LIR Compiler C11 Backend */\n");
    try w.writeAll("#if defined(__APPLE__)\n#ifndef _DARWIN_C_SOURCE\n#define _DARWIN_C_SOURCE 1\n#endif\n#elif defined(__FreeBSD__)\n#ifndef __BSD_VISIBLE\n#define __BSD_VISIBLE 1\n#endif\n#else\n#ifndef _POSIX_C_SOURCE\n#define _POSIX_C_SOURCE 200809L\n#endif\n#endif\n");
    try w.writeAll("#define _CRT_RAND_S\n");
    if (caps.has_net) {
        try w.writeAll("#ifdef _WIN32\n#include <winsock2.h>\n#include <ws2tcpip.h>\n#endif\n");
    }
    try w.writeAll(
        \\#include <stdint.h>
        \\#include <stdbool.h>
        \\#include <stddef.h>
        \\#include <stdio.h>
        \\#include <stdlib.h>
        \\#include <string.h>
        \\#include <math.h>
        \\#include <fcntl.h>
        \\#include <errno.h>
        \\#ifdef _WIN32
        \\#include <windows.h>
        \\#include <io.h>
        \\#include <direct.h>
        \\#include <process.h>
        \\#include <sys/stat.h>
        \\#else
        \\#include <unistd.h>
        \\#include <time.h>
        \\#include <sys/stat.h>
        \\#include <sys/types.h>
        \\#ifdef __APPLE__
        \\#include <stdlib.h>
        \\#endif
        \\#ifdef __linux__
        \\#include <sys/random.h>
        \\#include <sys/ioctl.h>
        \\#include <termios.h>
        \\#endif
        \\#ifdef __wasi__
        \\#include <wasi/api.h>
        \\#endif
        \\#endif
        \\
    );
    if (caps.has_net) {
        try w.writeAll(
            \\#ifndef _WIN32
            \\#include <sys/socket.h>
            \\#include <netinet/in.h>
            \\#include <arpa/inet.h>
            \\#endif
            \\
        );
    }
    if (caps.has_threads) {
        try w.writeAll(
            \\#if !defined(_WIN32) && !defined(__wasi__)
            \\#include <pthread.h>
            \\#endif
            \\
        );
    }

    try w.print("#define LIR_HAS_THREADS {d}\n", .{@as(u8, @intFromBool(caps.has_threads))});
    try w.writeAll(
        \\
        \\#if defined(__GNUC__) || defined(__clang__)
        \\#define LIR_NORETURN __attribute__((noreturn))
        \\#define LIR_TRAP() __builtin_trap()
        \\#define LIR_LIKELY(x) __builtin_expect(!!(x), 1)
        \\#else
        \\#define LIR_NORETURN
        \\#define LIR_TRAP() abort()
        \\#define LIR_LIKELY(x) (x)
        \\#endif
        \\
        \\static int lir_g_argc = 0;
        \\static char **lir_g_argv = NULL;
        \\static uint64_t lir_heap_secret = 0x9e3779b97f4a7c15ULL;
        \\
        \\static LIR_NORETURN void lir_trap(void) { LIR_TRAP(); abort(); }
        \\static inline void lir_chk_ptr_n(uint64_t p, size_t acc_sz);
        \\static inline void lir_chk_ptr(uint64_t p) { lir_chk_ptr_n(p, 1u); }
        \\static inline double lir_u2d(uint64_t u) { double d; memcpy(&d, &u, 8); return d; }
        \\static inline uint64_t lir_d2u(double d) { uint64_t u; memcpy(&u, &d, 8); return u; }
        \\static inline float lir_u2f(uint64_t u) { uint32_t w = (uint32_t)u; float f; memcpy(&f, &w, 4); return f; }
        \\static inline uint64_t lir_f2u(float f) { uint32_t w; memcpy(&w, &f, 4); return (uint64_t)w; }
        \\
        \\static uint64_t lir_random_u64(void);
        \\
        \\static int64_t lir_div_i64(int64_t a, int64_t b) {
        \\    if (b == 0 || (a == INT64_MIN && b == -1)) lir_trap();
        \\    return a / b;
        \\}
        \\static int64_t lir_mod_i64(int64_t a, int64_t b) {
        \\    if (b == 0 || (a == INT64_MIN && b == -1)) lir_trap();
        \\    return a % b;
        \\}
        \\static uint64_t lir_shl(uint64_t a, uint64_t b) { if (b >= 64ULL) lir_trap(); return a << b; }
        \\static uint64_t lir_ushr(uint64_t a, uint64_t b) { if (b >= 64ULL) lir_trap(); return a >> b; }
        \\static uint64_t lir_shr(uint64_t a, uint64_t b) {
        \\    if (b >= 64ULL) lir_trap();
        \\    if (b == 0ULL) return a;
        \\    return ((int64_t)a < 0) ? ~((~a) >> b) : (a >> b);
        \\}
        \\static inline uint64_t lir_popcount(uint64_t x) {
        \\#if defined(__GNUC__) || defined(__clang__)
        \\    return (uint64_t)__builtin_popcountll((unsigned long long)x);
        \\#else
        \\    uint64_t c = 0; while (x) { c += (x & 1ULL); x >>= 1; } return c;
        \\#endif
        \\}
        \\static inline uint64_t lir_clz(uint64_t x) {
        \\    if (x == 0ULL) return 64ULL;
        \\#if defined(__GNUC__) || defined(__clang__)
        \\    return (uint64_t)__builtin_clzll((unsigned long long)x);
        \\#else
        \\    uint64_t c = 0; while ((x & (1ULL << 63)) == 0ULL) { c++; x <<= 1; } return c;
        \\#endif
        \\}
        \\static inline uint64_t lir_ctz(uint64_t x) {
        \\    if (x == 0ULL) return 64ULL;
        \\#if defined(__GNUC__) || defined(__clang__)
        \\    return (uint64_t)__builtin_ctzll((unsigned long long)x);
        \\#else
        \\    uint64_t c = 0; while ((x & 1ULL) == 0ULL) { c++; x >>= 1; } return c;
        \\#endif
        \\}
        \\static inline uint64_t lir_bswap(uint64_t x) {
        \\#if defined(__GNUC__) || defined(__clang__)
        \\    return (uint64_t)__builtin_bswap64((unsigned long long)x);
        \\#elif defined(_MSC_VER)
        \\    return (uint64_t)_byteswap_uint64(x);
        \\#else
        \\    return ((x>>56)&0xff)|((x>>40)&0xff00)|((x>>24)&0xff0000)|((x>>8)&0xff000000ULL)|((x&0xff000000ULL)<<8)|((x&0xff0000ULL)<<24)|((x&0xff00ULL)<<40)|((x&0xffULL)<<56);
        \\#endif
        \\}
        \\static int64_t lir_checked_add(int64_t a, int64_t b) {
        \\    if ((b > 0 && a > INT64_MAX - b) || (b < 0 && a < INT64_MIN - b)) lir_trap();
        \\    return a + b;
        \\}
        \\static int64_t lir_checked_sub(int64_t a, int64_t b) {
        \\    if ((b < 0 && a > INT64_MAX + b) || (b > 0 && a < INT64_MIN + b)) lir_trap();
        \\    return a - b;
        \\}
        \\static int64_t lir_checked_mul(int64_t a, int64_t b) {
        \\    if (a == 0 || b == 0) return 0;
        \\    if (a > 0) {
        \\        if (b > 0) { if (a > INT64_MAX / b) lir_trap(); }
        \\        else { if (b < INT64_MIN / a) lir_trap(); }
        \\    } else {
        \\        if (b > 0) { if (a < INT64_MIN / b) lir_trap(); }
        \\        else { if (a != 0 && b < INT64_MAX / a) lir_trap(); }
        \\    }
        \\    return a * b;
        \\}
        \\
        \\static void lir_secure_zero_mem(void *p, size_t n) {
        \\    volatile uint8_t *vp = (volatile uint8_t *)p;
        \\    while (n--) *vp++ = 0;
        \\}
        \\
        \\/* Hardened Heap Safety Registry: exact spatial OOB + temporal UAF + quarantine */
        \\#define LIR_ALLOC_LIVE 1u
        \\#define LIR_ALLOC_FREED 2u
        \\#define LIR_REDZONE_TAIL 16u
        \\#define LIR_QUARANTINE_CAP 1024u
        \\typedef struct {
        \\    uint64_t raw_start;
        \\    uint64_t user_start;
        \\    uint64_t user_end;
        \\    uint64_t raw_end;
        \\    size_t req_size;
        \\    uint8_t state;
        \\    uint8_t kind;
        \\} lir_alloc_rec_t;
        \\static lir_alloc_rec_t *lir_recs = NULL;
        \\static size_t lir_recs_len = 0;
        \\static size_t lir_recs_cap = 0;
        \\static uint64_t lir_heap_min = UINT64_MAX;
        \\static uint64_t lir_heap_max = 0ULL;
        \\static int lir_last_valid = 0;
        \\static uint64_t lir_last_user = 0ULL;
        \\static uint64_t lir_last_end = 0ULL;
        \\
        \\/* Per-page chunk cache.
        \\
        \\   The one-entry cache above is exact but only for the most recent
        \\   chunk, and a numeric kernel alternates between buffers on every
        \\   iteration: `a[i] = f(b[i], c[i])` misses on each access, falls into
        \\   lir_chk_ptr_slow, takes the heap lock and binary-searches the record
        \\   array. Measured on a 272x256 blocked matmul: 246 us/position with
        \\   the single entry, 157 us with four entries, 49 us when the probe is
        \\   removed entirely - so the misses were the bulk of the kernel's cost.
        \\
        \\   This keeps eight entries keyed by 4 KiB page, which needs no scan:
        \\   one shift, one indexed load and one comparison. Entries are only
        \\   ever filled from a path that already proved the address belongs to a
        \\   live chunk, so a hit is exactly as sound as the probe it replaces;
        \\   lir_free_internal clears the table, so a freed chunk can never be
        \\   hit. */
        \\#define LIR_CHUNK_CACHE 8
        \\static uint64_t lir_cc_page[LIR_CHUNK_CACHE] = { 0 };
        \\static uint64_t lir_cc_lo[LIR_CHUNK_CACHE] = { 0 };
        \\static uint64_t lir_cc_hi[LIR_CHUNK_CACHE] = { 0 };
        \\static inline void lir_cc_clear(void) {
        \\    for (int i = 0; i < LIR_CHUNK_CACHE; i++) lir_cc_page[i] = 0;
        \\}
        \\static inline void lir_cc_fill(uint64_t p, uint64_t lo, uint64_t hi) {
        \\    const uint64_t page = p >> 12;
        \\    const int i = (int)(page & (LIR_CHUNK_CACHE - 1));
        \\    lir_cc_page[i] = page;
        \\    lir_cc_lo[i] = lo;
        \\    lir_cc_hi[i] = hi;
        \\}
        \\static void *lir_q_ring[LIR_QUARANTINE_CAP];
        \\static size_t lir_q_head = 0;
        \\static size_t lir_q_cnt = 0;
        \\#if LIR_HAS_THREADS
        \\static volatile int lir_heap_spin = 0;
        \\static inline void lir_heap_lock(void) { while (__sync_lock_test_and_set(&lir_heap_spin, 1)) {} }
        \\static inline void lir_heap_unlock(void) { __sync_lock_release(&lir_heap_spin); }
        \\#else
        \\static inline void lir_heap_lock(void) {}
        \\static inline void lir_heap_unlock(void) {}
        \\#endif
        \\
        \\static size_t lir_recs_lower_bound(uint64_t p) {
        \\    size_t lo = 0, hi = lir_recs_len;
        \\    while (lo < hi) {
        \\        size_t mid = lo + ((hi - lo) >> 1);
        \\        if (lir_recs[mid].raw_end <= p) lo = mid + 1;
        \\        else hi = mid;
        \\    }
        \\    return lo;
        \\}
        \\static void lir_recs_remove_overlap(uint64_t rs, uint64_t re) {
        \\    size_t idx = lir_recs_lower_bound(rs);
        \\    size_t del_end = idx;
        \\    while (del_end < lir_recs_len && lir_recs[del_end].raw_start < re) {
        \\        if (lir_recs[del_end].state == LIR_ALLOC_LIVE) break;
        \\        del_end++;
        \\    }
        \\    if (del_end > idx) {
        \\        size_t rem = lir_recs_len - del_end;
        \\        if (rem > 0) memmove(&lir_recs[idx], &lir_recs[del_end], rem * sizeof(lir_alloc_rec_t));
        \\        lir_recs_len -= (del_end - idx);
        \\    }
        \\}
        \\static void lir_recs_compact_freed(void) {
        \\    size_t w = 0;
        \\    for (size_t i = 0; i < lir_recs_len; i++) {
        \\        if (lir_recs[i].state == LIR_ALLOC_LIVE || (lir_recs_len - i) <= 2048u) {
        \\            lir_recs[w++] = lir_recs[i];
        \\        }
        \\    }
        \\    lir_recs_len = w;
        \\}
        \\static void lir_recs_insert(uint64_t user, size_t req_sz, uint64_t raw_end, uint8_t kind) {
        \\    uint64_t rs = user - 16ULL;
        \\    lir_recs_remove_overlap(rs, raw_end);
        \\    if (lir_recs_len >= 16384u && lir_recs_len == lir_recs_cap) {
        \\        lir_recs_compact_freed();
        \\    }
        \\    if (lir_recs_len == lir_recs_cap) {
        \\        size_t ncap = lir_recs_cap ? (lir_recs_cap * 2u) : 64u;
        \\        lir_alloc_rec_t *nr = (lir_alloc_rec_t *)realloc(lir_recs, ncap * sizeof(lir_alloc_rec_t));
        \\        if (!nr) lir_trap();
        \\        lir_recs = nr;
        \\        lir_recs_cap = ncap;
        \\    }
        \\    size_t pos = lir_recs_lower_bound(rs);
        \\    if (pos < lir_recs_len) {
        \\        memmove(&lir_recs[pos + 1], &lir_recs[pos], (lir_recs_len - pos) * sizeof(lir_alloc_rec_t));
        \\    }
        \\    lir_recs[pos].raw_start = rs;
        \\    lir_recs[pos].user_start = user;
        \\    lir_recs[pos].user_end = user + (uint64_t)req_sz;
        \\    lir_recs[pos].raw_end = raw_end;
        \\    lir_recs[pos].req_size = req_sz;
        \\    lir_recs[pos].state = LIR_ALLOC_LIVE;
        \\    lir_recs[pos].kind = kind;
        \\    lir_recs_len++;
        \\    if (rs < lir_heap_min) lir_heap_min = rs;
        \\    if (raw_end > lir_heap_max) lir_heap_max = raw_end;
        \\#if !LIR_HAS_THREADS
        \\    lir_last_user = user;
        \\    lir_last_end = user + (uint64_t)req_sz;
        \\    lir_last_valid = 1;
        \\    lir_cc_fill(user, user, lir_last_end);
        \\#endif
        \\}
        \\static void lir_chk_ptr_slow(uint64_t p, size_t acc_sz) {
        \\    lir_heap_lock();
        \\    if (p < lir_heap_min || p >= lir_heap_max) { lir_heap_unlock(); return; }
        \\    size_t idx = lir_recs_lower_bound(p);
        \\    if (idx < lir_recs_len) {
        \\        const lir_alloc_rec_t *r = &lir_recs[idx];
        \\        if (p >= r->raw_start && p < r->raw_end) {
        \\            if (r->state != LIR_ALLOC_LIVE) { lir_heap_unlock(); lir_trap(); }
        \\            if (p < r->user_start || p > r->user_end || acc_sz > (size_t)(r->user_end - p)) {
        \\                lir_heap_unlock();
        \\                lir_trap();
        \\            }
        \\#if !LIR_HAS_THREADS
        \\            lir_last_user = r->user_start;
        \\            lir_last_end = r->user_end;
        \\            lir_last_valid = 1;
        \\            lir_cc_fill(p, r->user_start, r->user_end);
        \\#endif
        \\        }
        \\    }
        \\    lir_heap_unlock();
        \\}
        \\static inline void lir_chk_ptr_n(uint64_t p, size_t acc_sz) {
        \\#if LIR_HAS_THREADS
        \\    if (p < 4096ULL || p >= 0x800000000000ULL) lir_trap();
        \\    if (p > UINT64_MAX - (uint64_t)acc_sz) lir_trap();
        \\    lir_chk_ptr_slow(p, acc_sz);
        \\#else
        \\    /* Keep this body down to a handful of straight-line compares.
        \\
        \\       Measured on a 272x256 blocked matmul: with the range checks left in
        \\       front, the emitted C runs at 118 us/position; with those few lines
        \\       deleted it runs at 44 us. The checks themselves are not the cost -
        \\       they are two compares on cached values - the cost was GCC giving up
        \\       and keeping every value in memory because the function was too big
        \\       to inline. So: page probe, most-recent-chunk probe, and a single
        \\       fast accept for anything the allocator never handed out (the
        \\       addressable range where no record can live), and only then the
        \\       out-of-line verifier - which does the range checks itself. */
        \\    const uint64_t page = p >> 12;
        \\    const int ci = (int)(page & (LIR_CHUNK_CACHE - 1));
        \\    const uint64_t clo = lir_cc_lo[ci], chi = lir_cc_hi[ci];
        \\    if (LIR_LIKELY(lir_cc_page[ci] == page && p >= clo && p <= chi && acc_sz <= (size_t)(chi - p))) return;
        \\    if (LIR_LIKELY(lir_last_valid && p >= lir_last_user && p <= lir_last_end && acc_sz <= (size_t)(lir_last_end - p))) return;
        \\    if (LIR_LIKELY(p < lir_heap_min || p >= lir_heap_max)) return;
        \\    lir_chk_ptr_slow(p, acc_sz);
        \\#endif
        \\}
        \\static size_t lir_chk_cstr(uint64_t p) {
        \\    lir_chk_ptr_n(p, 1u);
        \\    lir_heap_lock();
        \\    if (p >= lir_heap_min && p < lir_heap_max) {
        \\        size_t idx = lir_recs_lower_bound(p);
        \\        if (idx < lir_recs_len) {
        \\            const lir_alloc_rec_t *r = &lir_recs[idx];
        \\            if (p >= r->raw_start && p < r->raw_end) {
        \\                if (r->state != LIR_ALLOC_LIVE || p < r->user_start || p >= r->user_end) {
        \\                    lir_heap_unlock();
        \\                    lir_trap();
        \\                }
        \\                size_t avail = (size_t)(r->user_end - p);
        \\                const uint8_t *z = (const uint8_t *)memchr((const void *)(uintptr_t)p, 0, avail);
        \\                if (!z) { lir_heap_unlock(); lir_trap(); }
        \\                size_t len = (size_t)(z - (const uint8_t *)(uintptr_t)p);
        \\                lir_heap_unlock();
        \\                return len;
        \\            }
        \\        }
        \\    }
        \\    lir_heap_unlock();
        \\    return strlen((const char *)(uintptr_t)p);
        \\}
        \\
        \\/* Heap header: [-16] canary, [-8] byte length (matches LIR string ABI) */
        \\static uint64_t lir_alloc_raw(size_t span_sz, size_t hdr_len, uint8_t kind) {
        \\    size_t total = 16u + span_sz + LIR_REDZONE_TAIL;
        \\    uint64_t *raw = (uint64_t *)calloc(1, total);
        \\    if (!raw) lir_trap();
        \\    raw[0] = 0x4C49524845415031ULL ^ lir_heap_secret;
        \\    raw[1] = (uint64_t)hdr_len;
        \\    uint64_t tail_c = ((uint64_t)hdr_len ^ 0xA55A5AA5C33C3CC3ULL ^ lir_heap_secret);
        \\    memcpy(((uint8_t *)(raw + 2)) + span_sz, &tail_c, 8);
        \\    uint64_t user = (uint64_t)(uintptr_t)(raw + 2);
        \\    uint64_t raw_end = user + (uint64_t)span_sz + (uint64_t)LIR_REDZONE_TAIL;
        \\    lir_heap_lock();
        \\    lir_recs_insert(user, span_sz, raw_end, kind);
        \\    lir_heap_unlock();
        \\    return user;
        \\}
        \\static void lir_free_internal(uint64_t ptr, int expected_kind) {
        \\    if (ptr == 0ULL) return;
        \\#ifdef __wasi__
        \\    if (ptr < 64ULL) lir_trap();
        \\#else
        \\    if (ptr < 4096ULL || ptr >= 0x800000000000ULL) lir_trap();
        \\#endif
        \\    lir_heap_lock();
        \\    size_t idx = lir_recs_lower_bound(ptr);
        \\    if (idx >= lir_recs_len || lir_recs[idx].user_start != ptr || lir_recs[idx].state != LIR_ALLOC_LIVE) {
        \\        lir_heap_unlock();
        \\        lir_trap();
        \\    }
        \\    if (expected_kind >= 0 && (int)lir_recs[idx].kind != expected_kind) {
        \\        lir_heap_unlock();
        \\        lir_trap();
        \\    }
        \\    size_t span = lir_recs[idx].req_size;
        \\    uint64_t *raw = ((uint64_t *)(uintptr_t)ptr) - 2;
        \\    if (raw[0] != (0x4C49524845415031ULL ^ lir_heap_secret)) {
        \\        lir_heap_unlock();
        \\        lir_trap();
        \\    }
        \\    uint64_t exp_tail = (raw[1] ^ 0xA55A5AA5C33C3CC3ULL ^ lir_heap_secret);
        \\    uint64_t got_tail = 0ULL;
        \\    memcpy(&got_tail, ((const uint8_t *)(uintptr_t)ptr) + span, 8);
        \\    if (got_tail != exp_tail) {
        \\        lir_heap_unlock();
        \\        lir_trap();
        \\    }
        \\    raw[0] = 0ULL;
        \\    lir_secure_zero_mem((void *)(uintptr_t)ptr, span);
        \\    lir_recs[idx].state = LIR_ALLOC_FREED;
        \\    lir_last_valid = 0;
        \\    lir_cc_clear();
        \\    void *to_release = NULL;
        \\    if (lir_q_cnt == LIR_QUARANTINE_CAP) {
        \\        to_release = lir_q_ring[lir_q_head];
        \\        lir_q_ring[lir_q_head] = (void *)raw;
        \\        lir_q_head = (lir_q_head + 1u) % LIR_QUARANTINE_CAP;
        \\    } else {
        \\        lir_q_ring[(lir_q_head + lir_q_cnt) % LIR_QUARANTINE_CAP] = (void *)raw;
        \\        lir_q_cnt++;
        \\    }
        \\    lir_heap_unlock();
        \\    if (to_release) free(to_release);
        \\}
        \\// @gemm_f64: C[m,n] = beta*C + op(A)@op(B). The reference the other
        \\// backends are checked against, with the same traps the native kernel
        \\// raises: unknown flag bits, negative or overflowing dimensions,
        \\// aliased C, and a null buffer.
        \\static void lir_gemm_trap(void) { fflush(stdout); abort(); }
        \\static uint64_t lir_gemm_f64_checked(const double *a, const double *b, double *c,
        \\                                    int64_t m_in, int64_t k_in, int64_t n_in, uint64_t flags) {
        \\    if ((flags & ~(uint64_t)7) != 0) lir_gemm_trap();
        \\    if (m_in < 0 || k_in < 0 || n_in < 0) lir_gemm_trap();
        \\    int64_t m = m_in, k = k_in, n = n_in;
        \\    if (m != 0 && n != 0 && k > INT64_MAX / m) lir_gemm_trap();
        \\    if (m != 0 && n != 0 && k > INT64_MAX / n) lir_gemm_trap();
        \\    const int ta = (flags & 2) != 0, tb = (flags & 4) != 0, acc = (flags & 1) != 0;
        \\    if (m > INT64_MAX / 8 || n > INT64_MAX / 8) lir_gemm_trap();
        \\    int64_t a_elems = ta ? k * m : m * k;
        \\    int64_t b_elems = tb ? n * k : k * n;
        \\    int64_t c_elems = m * n;
        \\    if (c_elems != 0) {
        \\        const char *c_lo = (const char *)c, *c_hi = c_lo + c_elems * 8;
        \\        if (a_elems != 0) { const char *lo = (const char *)a, *hi = lo + a_elems * 8; if (c_lo < hi && lo < c_hi) lir_gemm_trap(); }
        \\        if (b_elems != 0) { const char *lo = (const char *)b, *hi = lo + b_elems * 8; if (c_lo < hi && lo < c_hi) lir_gemm_trap(); }
        \\    }
        \\    if (m == 0 || n == 0) return 0;
        \\    if (k == 0) {
        \\        if (!acc) for (int64_t e = 0; e < c_elems; e++) c[e] = 0.0;
        \\        return 0;
        \\    }
        \\    if (!a || !b || !c) lir_gemm_trap();
        \\    for (int64_t r = 0; r < m; r++) {
        \\        for (int64_t j = 0; j < n; j++) {
        \\            double s = 0.0;
        \\            for (int64_t p = 0; p < k; p++) {
        \\                const double av = ta ? a[p * m + r] : a[r * k + p];
        \\                const double bv = tb ? b[j * k + p] : b[p * n + j];
        \\                s += av * bv;
        \\            }
        \\            const int64_t idx = r * n + j;
        \\            c[idx] = acc ? s + c[idx] : s;
        \\        }
        \\    }
        \\    return 0;
        \\}
        \\
        \\// @vnni_dot_u8_i8: exact i32 wrapping sum of (u8)x[i] * (i8)w[i], the
        \\// reference every other backend is checked against. n < 0 traps;
        \\// the spans are checked by the caller-side lir_chk_ptr_n below.
        \\static int64_t lir_vnni_dot_u8_i8(const uint8_t *x, const int8_t *w, int64_t n) {
        \\    if (n < 0) { fflush(stdout); abort(); }
        \\    int32_t acc = 0;
        \\    for (int64_t i = 0; i < n; i++) acc = (int32_t)((uint32_t)acc + (uint32_t)((int32_t)x[i] * (int32_t)w[i]));
        \\    return (int64_t)acc;
        \\}
        \\
        \\// @ce_head_f64: fused cross-entropy head. Same validation, traps and
        \\// 14-term exp / 3-term log2 series as the native kernel blob and the VM.
        \\static double lir_ce_pow2(int64_t k) {
        \\    if (k >= 1024) return 1.7976931348623157e308;
        \\    if (k < -1074) return 0.0;
        \\    if (k == -1074) return 4.9406564584124654e-324;
        \\    if (k <= -1022) { uint64_t b = (uint64_t)1 << (unsigned)(k + 1074); double d; memcpy(&d, &b, 8); return d; }
        \\    uint64_t b = ((uint64_t)(k + 1023)) << 52; double d; memcpy(&d, &b, 8); return d;
        \\}
        \\static double lir_ce_exp(double x) {
        \\    double xc = x;
        \\    if (xc > 700.0) xc = 700.0;
        \\    if (xc < -700.0) xc = -700.0;
        \\    double t = xc * 1.4426950408889634;
        \\    double lo = floor(t);
        \\    double frac = t - lo;
        \\    double y = frac * 0.6931471805599453;
        \\    double term = 1.0, s = 1.0;
        \\    for (int64_t k = 1; k <= 14; k++) { term = term * y / (double)k; s = s + term; }
        \\    return s * lir_ce_pow2((int64_t)lo);
        \\}
        \\static double lir_ce_log2(double x) {
        \\    if (x <= 0.0) return 0.0;
        \\    uint64_t b; memcpy(&b, &x, 8);
        \\    int64_t e = (int64_t)((b >> 52) & 2047u) - 1023;
        \\    double m = x * lir_ce_pow2(-e);
        \\    if (m < 1.0) { m = m * 2.0; e = e - 1; }
        \\    double z = (m - 1.0) / (m + 1.0);
        \\    double z2 = z * z;
        \\    double l = 2.0 * z * (1.0 + z2 / 3.0 + z2 * z2 / 5.0 + z2 * z2 * z2 / 7.0) * 1.4426950408889634;
        \\    return (double)e + l;
        \\}
        \\static uint64_t lir_ce_head_f64_checked(const double *h2, const double *head,
        \\                                        const int64_t *targets, double *dhead, double *dh2,
        \\                                        int64_t n_pos_in, uint64_t meta) {
        \\    if ((meta >> 49) != 0) lir_gemm_trap();
        \\    uint64_t v = meta & 0xFFFFFFu, d = (meta >> 24) & 0xFFFFFFu;
        \\    int backward = (int)((meta >> 48) & 1u);
        \\    if (v == 0 || d == 0 || v > 512) lir_gemm_trap();
        \\    if (n_pos_in < 0) lir_gemm_trap();
        \\    uint64_t n = (uint64_t)n_pos_in;
        \\    if (d != 0 && n > UINT64_MAX / d) lir_gemm_trap();
        \\    if (d != 0 && v > UINT64_MAX / d) lir_gemm_trap();
        \\    uint64_t h2_elems = n * d, head_elems = d * v;
        \\    if (h2_elems > (UINT64_MAX >> 3) || head_elems > (UINT64_MAX >> 3) || n > (UINT64_MAX >> 3)) lir_gemm_trap();
        \\    uint64_t h2_bytes = h2_elems * 8, head_bytes = head_elems * 8, tgt_bytes = n * 8;
        \\    if (h2_bytes != 0 && (uintptr_t)h2 > UINTPTR_MAX - h2_bytes) lir_gemm_trap();
        \\    if (head_bytes != 0 && (uintptr_t)head > UINTPTR_MAX - head_bytes) lir_gemm_trap();
        \\    if (tgt_bytes != 0 && (uintptr_t)targets > UINTPTR_MAX - tgt_bytes) lir_gemm_trap();
        \\    if (backward) {
        \\        if (head_bytes != 0 && (uintptr_t)dhead > UINTPTR_MAX - head_bytes) lir_gemm_trap();
        \\        if (h2_bytes != 0 && (uintptr_t)dh2 > UINTPTR_MAX - h2_bytes) lir_gemm_trap();
        \\        const char *dlo = (const char *)dhead, *dhi = dlo + head_bytes;
        \\        const char *hlo = (const char *)dh2, *hhi = hlo + h2_bytes;
        \\        if (head_bytes != 0) {
        \\            if (h2_bytes != 0) { const char *lo = (const char *)h2, *hi = lo + h2_bytes; if (dlo < hi && lo < dhi) lir_gemm_trap(); }
        \\            { const char *lo = (const char *)head, *hi = lo + head_bytes; if (dlo < hi && lo < dhi) lir_gemm_trap(); }
        \\            if (tgt_bytes != 0) { const char *lo = (const char *)targets, *hi = lo + tgt_bytes; if (dlo < hi && lo < dhi) lir_gemm_trap(); }
        \\            if (h2_bytes != 0) { if (dlo < hhi && hlo < dhi) lir_gemm_trap(); }
        \\        }
        \\        if (h2_bytes != 0) {
        \\            { const char *lo = (const char *)h2, *hi = lo + h2_bytes; if (hlo < hi && lo < hhi) lir_gemm_trap(); }
        \\            if (head_bytes != 0) { const char *lo = (const char *)head, *hi = lo + head_bytes; if (hlo < hi && lo < hhi) lir_gemm_trap(); }
        \\            if (tgt_bytes != 0) { const char *lo = (const char *)targets, *hi = lo + tgt_bytes; if (hlo < hi && lo < hhi) lir_gemm_trap(); }
        \\        }
        \\    }
        \\    double total = 0.0;
        \\    if (n == 0) { uint64_t out; double z = 0.0; memcpy(&out, &z, 8); return out; }
        \\    double logits[512];
        \\    double drow[512];
        \\    for (uint64_t t = 0; t < n; t++) {
        \\        for (uint64_t j = 0; j < v; j++) {
        \\            double a = 0.0;
        \\            for (uint64_t i = 0; i < d; i++) a += h2[t * d + i] * head[i * v + j];
        \\            logits[j] = a;
        \\        }
        \\        double mx = -1000000000.0;
        \\        for (uint64_t j = 0; j < v; j++) if (logits[j] > mx) mx = logits[j];
        \\        double den = 0.0;
        \\        for (uint64_t j = 0; j < v; j++) { double e = lir_ce_exp(logits[j] - mx); logits[j] = e; den += e; }
        \\        if (den <= 0.0) den = 1.0;
        \\        int64_t sym = targets[t];
        \\        int in_range = sym >= 0 && (uint64_t)sym < v;
        \\        double p_sym = in_range ? logits[sym] / den : 0.0;
        \\        if (p_sym > 0.0) total += -lir_ce_log2(p_sym);
        \\        if (backward) {
        \\            for (uint64_t j = 0; j < v; j++) drow[j] = logits[j] / den;
        \\            if (in_range) drow[sym] -= 1.0;
        \\            for (uint64_t i = 0; i < d; i++) {
        \\                double hv = h2[t * d + i];
        \\                double s = 0.0;
        \\                for (uint64_t j = 0; j < v; j++) {
        \\                    s += drow[j] * head[i * v + j];
        \\                    dhead[i * v + j] += hv * drow[j];
        \\                }
        \\                dh2[t * d + i] += s;
        \\            }
        \\        }
        \\    }
        \\    uint64_t out; memcpy(&out, &total, 8); return out;
        \\}
        \\
        \\// @swiglu_* / @dwconv1d_* / @win_attn_*: reference implementations with the
        \\// same validation, traps and arithmetic as the VM and the kernel blobs.
        \\static double lir_aux_sigmoid(double x) {
        \\    double ax = x;
        \\    if (x < 0.0) ax = 0.0 - x;
        \\    double e = lir_ce_exp(0.0 - ax);
        \\    double den = 1.0 + e;
        \\    if (x >= 0.0) return 1.0 / den;
        \\    return e / den;
        \\}
        \\static void lir_aux_span(uintptr_t p, uint64_t elems) {
        \\    if (elems > (UINT64_MAX >> 3)) lir_gemm_trap();
        \\    uint64_t bytes = elems * 8;
        \\    if (bytes != 0 && p > UINTPTR_MAX - bytes) lir_gemm_trap();
        \\}
        \\static int lir_aux_ov(uintptr_t a, uint64_t alen, uintptr_t b, uint64_t blen) {
        \\    return a < b + blen && b < a + alen;
        \\}
        \\static int64_t lir_swiglu_fwd_checked(const double *g, const double *u, double *out, int64_t n_in) {
        \\    if (n_in < 0) lir_gemm_trap();
        \\    uint64_t n = (uint64_t)n_in;
        \\    lir_aux_span((uintptr_t)g, n); lir_aux_span((uintptr_t)u, n); lir_aux_span((uintptr_t)out, n);
        \\    if (n != 0) {
        \\        uint64_t bytes = n * 8;
        \\        if (lir_aux_ov((uintptr_t)out, bytes, (uintptr_t)g, bytes)) lir_gemm_trap();
        \\        if (lir_aux_ov((uintptr_t)out, bytes, (uintptr_t)u, bytes)) lir_gemm_trap();
        \\        for (uint64_t i = 0; i < n; i++) out[i] = (g[i] * lir_aux_sigmoid(g[i])) * u[i];
        \\    }
        \\    return 0;
        \\}
        \\static int64_t lir_swiglu_bwd_checked(const double *da, const double *g, const double *u, double *dg, double *du, int64_t n_in) {
        \\    if (n_in < 0) lir_gemm_trap();
        \\    uint64_t n = (uint64_t)n_in;
        \\    lir_aux_span((uintptr_t)da, n); lir_aux_span((uintptr_t)g, n); lir_aux_span((uintptr_t)u, n);
        \\    lir_aux_span((uintptr_t)dg, n); lir_aux_span((uintptr_t)du, n);
        \\    if (n != 0) {
        \\        uint64_t bytes = n * 8;
        \\        uintptr_t ins[3] = { (uintptr_t)da, (uintptr_t)g, (uintptr_t)u };
        \\        uintptr_t outs[2] = { (uintptr_t)dg, (uintptr_t)du };
        \\        for (int oi = 0; oi < 2; oi++) {
        \\            for (int ii = 0; ii < 3; ii++) if (lir_aux_ov(outs[oi], bytes, ins[ii], bytes)) lir_gemm_trap();
        \\            for (int o2 = oi + 1; o2 < 2; o2++) if (lir_aux_ov(outs[oi], bytes, outs[o2], bytes)) lir_gemm_trap();
        \\        }
        \\        for (uint64_t i = 0; i < n; i++) {
        \\            double dd = da[i], ag = g[i], au = u[i];
        \\            double sg = lir_aux_sigmoid(ag);
        \\            dg[i] = dd * au * (sg * (1.0 + ag * (1.0 - sg)));
        \\            du[i] = dd * (ag * sg);
        \\        }
        \\    }
        \\    return 0;
        \\}
        \\static int64_t lir_dwconv1d_fwd_checked(const double *x, const double *w, double *out, int64_t t_in, int64_t d_in, int64_t win_in) {
        \\    if (t_in < 0 || d_in <= 0 || win_in <= 0 || win_in > 64) lir_gemm_trap();
        \\    uint64_t t_len = (uint64_t)t_in, d = (uint64_t)d_in, win = (uint64_t)win_in;
        \\    if (d != 0 && t_len > UINT64_MAX / d) lir_gemm_trap();
        \\    if (d != 0 && win > UINT64_MAX / d) lir_gemm_trap();
        \\    uint64_t x_elems = t_len * d, w_elems = d * win;
        \\    lir_aux_span((uintptr_t)x, x_elems); lir_aux_span((uintptr_t)w, w_elems); lir_aux_span((uintptr_t)out, x_elems);
        \\    if (x_elems != 0) {
        \\        if (lir_aux_ov((uintptr_t)out, x_elems * 8, (uintptr_t)x, x_elems * 8)) lir_gemm_trap();
        \\        if (lir_aux_ov((uintptr_t)out, x_elems * 8, (uintptr_t)w, w_elems * 8)) lir_gemm_trap();
        \\    }
        \\    for (uint64_t t = 0; t < t_len; t++) {
        \\        for (uint64_t c = 0; c < d; c++) {
        \\            double a = 0.0;
        \\            for (uint64_t j = 0; j < win; j++) {
        \\                int64_t back = (int64_t)t - (int64_t)win + 1 + (int64_t)j;
        \\                double v = 0.0;
        \\                if (back >= 0) v = x[(uint64_t)back * d + c];
        \\                a += v * w[c * win + j];
        \\            }
        \\            out[t * d + c] = a;
        \\        }
        \\    }
        \\    return 0;
        \\}
        \\static int64_t lir_dwconv1d_bwd_checked(const double *x, const double *w, const double *dout, double *dx, double *dw, int64_t t_in, uint64_t packed) {
        \\    if ((packed >> 48) != 0 || t_in < 0) lir_gemm_trap();
        \\    uint64_t d = packed & 0xFFFFFFFFu, win = (packed >> 32) & 0xFFFFu;
        \\    if (d == 0 || win == 0 || win > 64) lir_gemm_trap();
        \\    uint64_t t_len = (uint64_t)t_in;
        \\    if (t_len > UINT64_MAX / d || d > UINT64_MAX / win) lir_gemm_trap();
        \\    uint64_t x_elems = t_len * d, w_elems = d * win;
        \\    lir_aux_span((uintptr_t)x, x_elems); lir_aux_span((uintptr_t)w, w_elems);
        \\    lir_aux_span((uintptr_t)dout, x_elems); lir_aux_span((uintptr_t)dx, x_elems); lir_aux_span((uintptr_t)dw, w_elems);
        \\    if (x_elems != 0) {
        \\        uint64_t xb = x_elems * 8, wb = w_elems * 8;
        \\        uintptr_t ins[3] = { (uintptr_t)x, (uintptr_t)w, (uintptr_t)dout };
        \\        uint64_t insb[3] = { xb, wb, xb };
        \\        uintptr_t outs[2] = { (uintptr_t)dx, (uintptr_t)dw };
        \\        uint64_t outsb[2] = { xb, wb };
        \\        for (int oi = 0; oi < 2; oi++) {
        \\            for (int ii = 0; ii < 3; ii++) if (lir_aux_ov(outs[oi], outsb[oi], ins[ii], insb[ii])) lir_gemm_trap();
        \\            for (int o2 = oi + 1; o2 < 2; o2++) if (lir_aux_ov(outs[oi], outsb[oi], outs[o2], outsb[o2])) lir_gemm_trap();
        \\        }
        \\    }
        \\    for (uint64_t t = 0; t < t_len; t++) {
        \\        for (uint64_t c = 0; c < d; c++) {
        \\            double gc = dout[t * d + c];
        \\            for (uint64_t j = 0; j < win; j++) {
        \\                int64_t back = (int64_t)t - (int64_t)win + 1 + (int64_t)j;
        \\                double v = 0.0;
        \\                if (back >= 0) v = x[(uint64_t)back * d + c];
        \\                dw[c * win + j] += v * gc;
        \\                if (back >= 0) dx[(uint64_t)back * d + c] += w[c * win + j] * gc;
        \\            }
        \\        }
        \\    }
        \\    return 0;
        \\}
        \\typedef struct { uint64_t d, dqk, win; } lir_attn_dims;
        \\static lir_attn_dims lir_attn_parse_dims(uint64_t dims) {
        \\    if ((dims >> 48) != 0) lir_gemm_trap();
        \\    lir_attn_dims a;
        \\    a.d = dims & 0xFFFFu; a.dqk = (dims >> 16) & 0xFFFFu; a.win = (dims >> 32) & 0xFFFFu;
        \\    if (a.d == 0 || a.dqk == 0 || a.win == 0 || a.win > 64) lir_gemm_trap();
        \\    return a;
        \\}
        \\static int64_t lir_win_attn_fwd_checked(const double *q, const double *k, const double *v, double *out, int64_t t_in, uint64_t dims) {
        \\    lir_attn_dims a = lir_attn_parse_dims(dims);
        \\    if (t_in < 0) lir_gemm_trap();
        \\    uint64_t t_len = (uint64_t)t_in;
        \\    if (t_len != 0 && a.dqk > UINT64_MAX / t_len) lir_gemm_trap();
        \\    if (t_len != 0 && a.d > UINT64_MAX / t_len) lir_gemm_trap();
        \\    uint64_t q_elems = t_len * a.dqk, v_elems = t_len * a.d;
        \\    lir_aux_span((uintptr_t)q, q_elems); lir_aux_span((uintptr_t)k, q_elems);
        \\    lir_aux_span((uintptr_t)v, v_elems); lir_aux_span((uintptr_t)out, v_elems);
        \\    if (v_elems != 0) {
        \\        uint64_t qb = q_elems * 8, vb = v_elems * 8;
        \\        if (lir_aux_ov((uintptr_t)out, vb, (uintptr_t)q, qb)) lir_gemm_trap();
        \\        if (lir_aux_ov((uintptr_t)out, vb, (uintptr_t)k, qb)) lir_gemm_trap();
        \\        if (lir_aux_ov((uintptr_t)out, vb, (uintptr_t)v, vb)) lir_gemm_trap();
        \\    }
        \\    double score[64], prob[64];
        \\    double scale = 1.0 / sqrt((double)a.dqk);
        \\    for (uint64_t t = 0; t < t_len; t++) {
        \\        uint64_t from = (t + 1 > a.win) ? t + 1 - a.win : 0;
        \\        uint64_t n = t - from + 1;
        \\        double mx = -1e9;
        \\        for (uint64_t c = 0; c < n; c++) {
        \\            uint64_t j = from + c;
        \\            double s = 0.0;
        \\            for (uint64_t i = 0; i < a.dqk; i++) s += q[t * a.dqk + i] * k[j * a.dqk + i];
        \\            s *= scale; score[c] = s; if (s > mx) mx = s;
        \\        }
        \\        double den = 0.0;
        \\        for (uint64_t c = 0; c < n; c++) { double e = lir_ce_exp(score[c] - mx); prob[c] = e; den += e; }
        \\        if (den <= 0.0) den = 1.0;
        \\        for (uint64_t d3 = 0; d3 < a.d; d3++) {
        \\            double acc = 0.0;
        \\            for (uint64_t c = 0; c < n; c++) acc += (prob[c] / den) * v[(from + c) * a.d + d3];
        \\            out[t * a.d + d3] = acc;
        \\        }
        \\    }
        \\    return 0;
        \\}
        \\static int64_t lir_win_attn_bwd_checked(const int64_t *ptrs, int64_t t_in, uint64_t dims) {
        \\    lir_attn_dims a = lir_attn_parse_dims(dims);
        \\    if (t_in < 0) lir_gemm_trap();
        \\    uint64_t t_len = (uint64_t)t_in;
        \\    lir_aux_span((uintptr_t)ptrs, 7);
        \\    const double *q = (const double *)(uintptr_t)ptrs[0];
        \\    const double *k = (const double *)(uintptr_t)ptrs[1];
        \\    const double *v = (const double *)(uintptr_t)ptrs[2];
        \\    const double *datt = (const double *)(uintptr_t)ptrs[3];
        \\    double *dq = (double *)(uintptr_t)ptrs[4];
        \\    double *dk = (double *)(uintptr_t)ptrs[5];
        \\    double *dv = (double *)(uintptr_t)ptrs[6];
        \\    if (t_len != 0 && a.dqk > UINT64_MAX / t_len) lir_gemm_trap();
        \\    if (t_len != 0 && a.d > UINT64_MAX / t_len) lir_gemm_trap();
        \\    uint64_t q_elems = t_len * a.dqk, v_elems = t_len * a.d;
        \\    lir_aux_span((uintptr_t)q, q_elems); lir_aux_span((uintptr_t)k, q_elems);
        \\    lir_aux_span((uintptr_t)v, v_elems); lir_aux_span((uintptr_t)datt, v_elems);
        \\    lir_aux_span((uintptr_t)dq, q_elems); lir_aux_span((uintptr_t)dk, q_elems); lir_aux_span((uintptr_t)dv, v_elems);
        \\    if (v_elems != 0) {
        \\        uint64_t qb = q_elems * 8, vb = v_elems * 8;
        \\        uintptr_t ins[4] = { (uintptr_t)q, (uintptr_t)k, (uintptr_t)v, (uintptr_t)datt };
        \\        uint64_t insb[4] = { qb, qb, vb, vb };
        \\        uintptr_t outs[3] = { (uintptr_t)dq, (uintptr_t)dk, (uintptr_t)dv };
        \\        uint64_t outsb[3] = { qb, qb, vb };
        \\        for (int oi = 0; oi < 3; oi++) {
        \\            for (int ii = 0; ii < 4; ii++) if (lir_aux_ov(outs[oi], outsb[oi], ins[ii], insb[ii])) lir_gemm_trap();
        \\            for (int o2 = oi + 1; o2 < 3; o2++) if (lir_aux_ov(outs[oi], outsb[oi], outs[o2], outsb[o2])) lir_gemm_trap();
        \\        }
        \\    }
        \\    double score[64], prob[64], dp[64];
        \\    double scale = 1.0 / sqrt((double)a.dqk);
        \\    for (uint64_t t = 0; t < t_len; t++) {
        \\        uint64_t from = (t + 1 > a.win) ? t + 1 - a.win : 0;
        \\        uint64_t n = t - from + 1;
        \\        double mx = -1e9;
        \\        for (uint64_t c = 0; c < n; c++) {
        \\            uint64_t j = from + c;
        \\            double s = 0.0;
        \\            for (uint64_t i = 0; i < a.dqk; i++) s += q[t * a.dqk + i] * k[j * a.dqk + i];
        \\            s *= scale; score[c] = s; if (s > mx) mx = s;
        \\        }
        \\        double den = 0.0;
        \\        for (uint64_t c = 0; c < n; c++) { double e = lir_ce_exp(score[c] - mx); prob[c] = e; den += e; }
        \\        if (den <= 0.0) den = 1.0;
        \\        for (uint64_t c = 0; c < n; c++) {
        \\            double pr = prob[c] / den;
        \\            for (uint64_t d4 = 0; d4 < a.d; d4++) dv[(from + c) * a.d + d4] += pr * datt[t * a.d + d4];
        \\        }
        \\        double wsum = 0.0;
        \\        for (uint64_t c = 0; c < n; c++) {
        \\            double acc = 0.0;
        \\            for (uint64_t d5 = 0; d5 < a.d; d5++) acc += datt[t * a.d + d5] * v[(from + c) * a.d + d5];
        \\            dp[c] = acc;
        \\            wsum += (prob[c] / den) * acc;
        \\        }
        \\        for (uint64_t c = 0; c < n; c++) {
        \\            double ds = (prob[c] / den) * (dp[c] - wsum);
        \\            uint64_t jj = from + c;
        \\            for (uint64_t i = 0; i < a.dqk; i++) {
        \\                dq[t * a.dqk + i] += ds * scale * k[jj * a.dqk + i];
        \\                dk[jj * a.dqk + i] += ds * scale * q[t * a.dqk + i];
        \\            }
        \\        }
        \\    }
        \\    return 0;
        \\}
        \\static uint64_t lir_malloc(int64_t sz) {
        \\    if (sz <= 0 || sz > (256LL * 1024LL * 1024LL)) lir_trap();
        \\    return lir_alloc_raw((size_t)sz, (size_t)sz, 0u);
        \\}
        \\static void lir_free(uint64_t ptr) {
        \\    lir_free_internal(ptr, -1);
        \\}
        \\
        \\static uint64_t lir_str_len(uint64_t s) {
        \\    if (s == 0ULL) return 0ULL;
        \\    lir_chk_ptr_n(s, 1u);
        \\    return *(((const uint64_t *)(uintptr_t)s) - 1);
        \\}
        \\static uint64_t lir_str_alloc_bytes(const void *src, size_t len) {
        \\    uint64_t user = lir_alloc_raw(len + 1u, len, 3u);
        \\    uint8_t *dst = (uint8_t *)(uintptr_t)user;
        \\    if (len > 0 && src) memcpy(dst, src, len);
        \\    dst[len] = 0;
        \\    return user;
        \\}
        \\static uint64_t lir_str_new(uint64_t ptr, int64_t len, int has_len) {
        \\    if (has_len) {
        \\        if (len < 0 || len > 0x7FFFFFFFLL) lir_trap();
        \\        if (len == 0) return lir_str_alloc_bytes("", 0);
        \\        lir_chk_ptr_n(ptr, (size_t)len);
        \\        return lir_str_alloc_bytes((const void *)(uintptr_t)ptr, (size_t)len);
        \\    }
        \\    if (ptr == 0ULL) lir_trap();
        \\    size_t n = lir_chk_cstr(ptr);
        \\    return lir_str_alloc_bytes((const void *)(uintptr_t)ptr, n);
        \\}
        \\static void lir_print_str(uint64_t s, FILE *fp, int nl) {
        \\    size_t n = (size_t)lir_str_len(s);
        \\    if (n > 0) {
        \\        lir_chk_ptr_n(s, n);
        \\        fwrite((const void *)(uintptr_t)s, 1, n, fp);
        \\    }
        \\    if (nl) fputc('\n', fp);
        \\    fflush(fp);
        \\}
        \\static uint64_t lir_str_concat(uint64_t a, uint64_t b) {
        \\    size_t la = (size_t)lir_str_len(a), lb = (size_t)lir_str_len(b);
        \\    if (la > 0x7FFFFFFFu || lb > 0x7FFFFFFFu) lir_trap();
        \\    if (la > 0) lir_chk_ptr_n(a, la);
        \\    if (lb > 0) lir_chk_ptr_n(b, lb);
        \\    uint64_t res = lir_str_alloc_bytes(NULL, la + lb);
        \\    uint8_t *dst = (uint8_t *)(uintptr_t)res;
        \\    if (la > 0) memcpy(dst, (const void *)(uintptr_t)a, la);
        \\    if (lb > 0) memcpy(dst + la, (const void *)(uintptr_t)b, lb);
        \\    dst[la + lb] = 0;
        \\    return res;
        \\}
        \\static uint64_t lir_str_eq(uint64_t a, uint64_t b) {
        \\    size_t la = (size_t)lir_str_len(a), lb = (size_t)lir_str_len(b);
        \\    if (la != lb) return 0ULL;
        \\    if (la == 0) return 1ULL;
        \\    lir_chk_ptr_n(a, la); lir_chk_ptr_n(b, lb);
        \\    return memcmp((const void *)(uintptr_t)a, (const void *)(uintptr_t)b, la) == 0 ? 1ULL : 0ULL;
        \\}
        \\static uint64_t lir_str_sub(uint64_t s, int64_t st, int64_t arg2, int is_slice) {
        \\    size_t n = (size_t)lir_str_len(s);
        \\    if (n > 0) lir_chk_ptr_n(s, n);
        \\    if (st < 0 || (size_t)st >= n) return lir_str_alloc_bytes("", 0);
        \\    size_t s0 = (size_t)st;
        \\    size_t ln = is_slice ? (arg2 <= (int64_t)s0 ? 0u : (size_t)(arg2 - (int64_t)s0)) : (arg2 <= 0 ? 0u : (size_t)arg2);
        \\    if (ln > n - s0) ln = n - s0;
        \\    return lir_str_alloc_bytes((const uint8_t *)(uintptr_t)s + s0, ln);
        \\}
        \\static int64_t lir_str_char_at(uint64_t s, int64_t idx) {
        \\    size_t n = (size_t)lir_str_len(s);
        \\    if (idx < 0 || (size_t)idx >= n) lir_trap();
        \\    lir_chk_ptr_n(s + (uint64_t)idx, 1u);
        \\    return (int64_t)((const uint8_t *)(uintptr_t)s)[(size_t)idx];
        \\}
        \\static uint64_t lir_int_to_str(int64_t v) {
        \\    char buf[32];
        \\    int n = snprintf(buf, sizeof(buf), "%lld", (long long)v);
        \\    return lir_str_alloc_bytes(buf, n > 0 ? (size_t)n : 0u);
        \\}
        \\static int64_t lir_str_to_int(uint64_t s) {
        \\    size_t n = (size_t)lir_str_len(s);
        \\    if (n == 0) return 0;
        \\    (void)lir_chk_cstr(s);
        \\    return (int64_t)strtoll((const char *)(uintptr_t)s, NULL, 10);
        \\}
        \\static uint64_t lir_float_to_str(uint64_t bits) {
        \\    char buf[96];
        \\    size_t pos = 0;
        \\    double x = lir_u2d(bits);
        \\    if (x != x) {
        \\        return lir_str_alloc_bytes("nan", 3);
        \\    }
        \\    int neg = (bits >> 63) & 1;
        \\    if (neg) buf[pos++] = '-';
        \\    double ax = fabs(x);
        \\    if (ax == HUGE_VAL || isinf(ax)) {
        \\        memcpy(buf + pos, "inf", 3); pos += 3;
        \\        return lir_str_alloc_bytes(buf, pos);
        \\    }
        \\    if (ax == 0.0) {
        \\        memcpy(buf + pos, "0.0", 3); pos += 3;
        \\        return lir_str_alloc_bytes(buf, pos);
        \\    }
        \\    int use_sci = 0;
        \\    int exp10 = 0;
        \\    if (ax >= 1.0e15) {
        \\        use_sci = 1;
        \\        while (ax >= 10.0) { ax *= 0.1; exp10++; }
        \\    } else if (ax < 1.0e-4) {
        \\        use_sci = 1;
        \\        for (int it = 0; it < 350 && ax < 1.0; it++) { ax *= 10.0; exp10--; }
        \\    }
        \\    int64_t ip = (int64_t)ax;
        \\    int64_t fp = (int64_t)((ax - (double)ip) * 1000000.0 + 0.5);
        \\    if (fp >= 1000000) { fp -= 1000000; ip++; }
        \\    pos += (size_t)snprintf(buf + pos, sizeof(buf) - pos, "%lld.", (long long)ip);
        \\    char fbuf[6];
        \\    for (int k = 5; k >= 0; k--) { fbuf[k] = (char)('0' + (fp % 10)); fp /= 10; }
        \\    int flen = 6;
        \\    while (flen > 1 && fbuf[flen - 1] == '0') flen--;
        \\    memcpy(buf + pos, fbuf, (size_t)flen);
        \\    pos += (size_t)flen;
        \\    if (use_sci) {
        \\        buf[pos++] = 'e';
        \\        buf[pos++] = (exp10 >= 0) ? '+' : '-';
        \\        int ae = (exp10 >= 0) ? exp10 : -exp10;
        \\        pos += (size_t)snprintf(buf + pos, sizeof(buf) - pos, "%d", ae);
        \\    }
        \\    return lir_str_alloc_bytes(buf, pos);
        \\}
        \\static uint64_t lir_str_to_float(uint64_t s) {
        \\    size_t n = (size_t)lir_str_len(s);
        \\    if (n == 0) return lir_d2u(0.0);
        \\    (void)lir_chk_cstr(s);
        \\    return lir_d2u(strtod((const char *)(uintptr_t)s, NULL));
        \\}
        \\
        \\typedef struct { int64_t len; int64_t cap; uint64_t *data; } lir_array_t;
        \\static uint64_t lir_array_new(int64_t cap) {
        \\    if (cap < 8) cap = 8;
        \\    if (cap > (1LL << 28)) lir_trap();
        \\    uint64_t h = lir_alloc_raw(sizeof(lir_array_t), sizeof(lir_array_t), 1u);
        \\    lir_array_t *a = (lir_array_t *)(uintptr_t)h;
        \\    a->cap = cap;
        \\    a->data = (uint64_t *)calloc((size_t)cap, sizeof(uint64_t));
        \\    if (!a->data) lir_trap();
        \\    return h;
        \\}
        \\static void lir_array_push(uint64_t h, uint64_t val) {
        \\    lir_chk_ptr_n(h, sizeof(lir_array_t));
        \\    lir_array_t *a = (lir_array_t *)(uintptr_t)h;
        \\    if (a->len >= a->cap) {
        \\        int64_t nc = a->cap * 2;
        \\        uint64_t *nd = (uint64_t *)realloc(a->data, (size_t)nc * sizeof(uint64_t));
        \\        if (!nd) lir_trap();
        \\        a->data = nd; a->cap = nc;
        \\    }
        \\    a->data[a->len++] = val;
        \\}
        \\static uint64_t lir_array_get(uint64_t h, int64_t idx) {
        \\    lir_chk_ptr_n(h, sizeof(lir_array_t));
        \\    lir_array_t *a = (lir_array_t *)(uintptr_t)h;
        \\    if (idx < 0 || idx >= a->len) lir_trap();
        \\    return a->data[idx];
        \\}
        \\static uint64_t lir_array_set(uint64_t h, int64_t idx, uint64_t val) {
        \\    lir_chk_ptr_n(h, sizeof(lir_array_t));
        \\    lir_array_t *a = (lir_array_t *)(uintptr_t)h;
        \\    if (idx < 0 || idx >= a->len) lir_trap();
        \\    a->data[idx] = val;
        \\    return val;
        \\}
        \\static int64_t lir_array_len(uint64_t h) {
        \\    lir_chk_ptr_n(h, sizeof(lir_array_t));
        \\    return ((lir_array_t *)(uintptr_t)h)->len;
        \\}
        \\static void lir_array_free(uint64_t h) {
        \\    if (!h) return;
        \\    lir_chk_ptr_n(h, sizeof(lir_array_t));
        \\    lir_array_t *a = (lir_array_t *)(uintptr_t)h;
        \\    if (a->data) { lir_secure_zero_mem(a->data, (size_t)a->cap * 8u); free(a->data); a->data = NULL; }
        \\    lir_free_internal(h, 1);
        \\}
        \\static uint64_t lir_str_split(uint64_t s, uint64_t delim) {
        \\    size_t sl = (size_t)lir_str_len(s), dl = (size_t)lir_str_len(delim);
        \\    if (sl > 0) lir_chk_ptr_n(s, sl);
        \\    if (dl > 0) lir_chk_ptr_n(delim, dl);
        \\    uint64_t arr = lir_array_new(8);
        \\    const char *sp = (const char *)(uintptr_t)s;
        \\    const char *dp = (const char *)(uintptr_t)delim;
        \\    if (dl == 0) { lir_array_push(arr, lir_str_alloc_bytes(sp, sl)); return arr; }
        \\    size_t start = 0;
        \\    for (size_t i = 0; i + dl <= sl; ) {
        \\        if (memcmp(sp + i, dp, dl) == 0) {
        \\            lir_array_push(arr, lir_str_alloc_bytes(sp + start, i - start));
        \\            i += dl; start = i;
        \\        } else { i++; }
        \\    }
        \\    lir_array_push(arr, lir_str_alloc_bytes(sp + start, sl - start));
        \\    return arr;
        \\}
        \\
        \\typedef struct { uint64_t state; uint64_t key; uint64_t val; } lir_map_ent_t;
        \\typedef struct { int64_t len; int64_t cap; lir_map_ent_t *ents; uint64_t flags; int64_t load; } lir_map_t;
        \\static uint64_t lir_map_hash(uint64_t k, uint64_t flags) {
        \\    if (flags & 1ULL) {
        \\        size_t n = (size_t)lir_str_len(k);
        \\        const uint8_t *p = (const uint8_t *)(uintptr_t)k;
        \\        uint64_t h = 14695981039346656037ULL ^ lir_heap_secret;
        \\        for (size_t i = 0; i < n; i++) { h ^= p[i]; h *= 1099511628211ULL; }
        \\        return h;
        \\    }
        \\    uint64_t x = k ^ lir_heap_secret;
        \\    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
        \\    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
        \\    return x ^ (x >> 31);
        \\}
        \\static int lir_map_key_eq(uint64_t a, uint64_t b, uint64_t flags) {
        \\    return (flags & 1ULL) ? (int)lir_str_eq(a, b) : (a == b);
        \\}
        \\static uint64_t lir_map_new(uint64_t flags) {
        \\    uint64_t h = lir_alloc_raw(sizeof(lir_map_t), sizeof(lir_map_t), 2u);
        \\    lir_map_t *m = (lir_map_t *)(uintptr_t)h;
        \\    m->cap = 16; m->flags = flags;
        \\    m->ents = (lir_map_ent_t *)calloc(16, sizeof(lir_map_ent_t));
        \\    if (!m->ents) lir_trap();
        \\    return h;
        \\}
        \\static void lir_map_rehash(lir_map_t *m, int64_t ncap) {
        \\    lir_map_ent_t *ne = (lir_map_ent_t *)calloc((size_t)ncap, sizeof(lir_map_ent_t));
        \\    if (!ne) lir_trap();
        \\    uint64_t mask = (uint64_t)(ncap - 1);
        \\    for (int64_t i = 0; i < m->cap; i++) {
        \\        if (m->ents[i].state == 1) {
        \\            uint64_t idx = lir_map_hash(m->ents[i].key, m->flags) & mask;
        \\            while (ne[idx].state == 1) idx = (idx + 1) & mask;
        \\            ne[idx] = m->ents[i];
        \\        }
        \\    }
        \\    free(m->ents); m->ents = ne; m->cap = ncap; m->load = m->len;
        \\}
        \\static void lir_map_set(uint64_t h, uint64_t k, uint64_t v) {
        \\    lir_chk_ptr_n(h, sizeof(lir_map_t));
        \\    lir_map_t *m = (lir_map_t *)(uintptr_t)h;
        \\    if ((m->load + 1) * 4 >= m->cap * 3) lir_map_rehash(m, m->cap * 2);
        \\    uint64_t key_stored = (m->flags & 1ULL) ? lir_str_alloc_bytes((const void *)(uintptr_t)k, (size_t)lir_str_len(k)) : k;
        \\    uint64_t mask = (uint64_t)(m->cap - 1), idx = lir_map_hash(k, m->flags) & mask;
        \\    int64_t tomb = -1;
        \\    for (;;) {
        \\        if (m->ents[idx].state == 0) {
        \\            size_t slot = (tomb >= 0) ? (size_t)tomb : (size_t)idx;
        \\            if (tomb < 0) m->load++;
        \\            m->ents[slot].state = 1; m->ents[slot].key = key_stored; m->ents[slot].val = v; m->len++;
        \\            return;
        \\        }
        \\        if (m->ents[idx].state == 1 && lir_map_key_eq(m->ents[idx].key, k, m->flags)) {
        \\            m->ents[idx].val = v; return;
        \\        }
        \\        if (m->ents[idx].state == 2 && tomb < 0) tomb = (int64_t)idx;
        \\        idx = (idx + 1) & mask;
        \\    }
        \\}
        \\static uint64_t lir_map_get(uint64_t h, uint64_t k) {
        \\    lir_chk_ptr_n(h, sizeof(lir_map_t));
        \\    lir_map_t *m = (lir_map_t *)(uintptr_t)h;
        \\    uint64_t mask = (uint64_t)(m->cap - 1), idx = lir_map_hash(k, m->flags) & mask;
        \\    for (;;) {
        \\        if (m->ents[idx].state == 0) return 0ULL;
        \\        if (m->ents[idx].state == 1 && lir_map_key_eq(m->ents[idx].key, k, m->flags)) return m->ents[idx].val;
        \\        idx = (idx + 1) & mask;
        \\    }
        \\}
        \\static uint64_t lir_map_has(uint64_t h, uint64_t k) {
        \\    lir_chk_ptr_n(h, sizeof(lir_map_t));
        \\    lir_map_t *m = (lir_map_t *)(uintptr_t)h;
        \\    uint64_t mask = (uint64_t)(m->cap - 1), idx = lir_map_hash(k, m->flags) & mask;
        \\    for (;;) {
        \\        if (m->ents[idx].state == 0) return 0ULL;
        \\        if (m->ents[idx].state == 1 && lir_map_key_eq(m->ents[idx].key, k, m->flags)) return 1ULL;
        \\        idx = (idx + 1) & mask;
        \\    }
        \\}
        \\static uint64_t lir_map_del(uint64_t h, uint64_t k) {
        \\    lir_chk_ptr_n(h, sizeof(lir_map_t));
        \\    lir_map_t *m = (lir_map_t *)(uintptr_t)h;
        \\    uint64_t mask = (uint64_t)(m->cap - 1), idx = lir_map_hash(k, m->flags) & mask;
        \\    for (;;) {
        \\        if (m->ents[idx].state == 0) return 0ULL;
        \\        if (m->ents[idx].state == 1 && lir_map_key_eq(m->ents[idx].key, k, m->flags)) {
        \\            m->ents[idx].state = 2; m->len--; return 1ULL;
        \\        }
        \\        idx = (idx + 1) & mask;
        \\    }
        \\}
        \\static void lir_map_free(uint64_t h) {
        \\    if (!h) return;
        \\    lir_chk_ptr_n(h, sizeof(lir_map_t));
        \\    lir_map_t *m = (lir_map_t *)(uintptr_t)h;
        \\    if (m->ents) { free(m->ents); m->ents = NULL; }
        \\    lir_free_internal(h, 2);
        \\}
        \\
        \\static int64_t lir_random_bytes_raw(uint8_t *p, int64_t n) {
        \\    if (n < 0) return -1;
        \\    if (n == 0) return 0;
        \\#if defined(_WIN32)
        \\    for (int64_t i = 0; i < n; ) {
        \\        unsigned int r = 0; rand_s(&r);
        \\        for (int b = 0; b < 4 && i < n; b++, i++) p[i] = (uint8_t)(r >> (b * 8));
        \\    }
        \\#elif defined(__APPLE__) || defined(__FreeBSD__)
        \\    arc4random_buf(p, (size_t)n);
        \\#elif defined(__wasi__)
        \\    __wasi_random_get(p, (__wasi_size_t)n);
        \\#elif defined(__linux__)
        \\    size_t done = 0;
        \\    while (done < (size_t)n) {
        \\        ssize_t r = getrandom(p + done, (size_t)n - done, 0);
        \\        if (r < 0) { if (errno == EINTR) continue; break; }
        \\        done += (size_t)r;
        \\    }
        \\    if (done < (size_t)n) {
        \\        int fd = open("/dev/urandom", O_RDONLY);
        \\        if (fd >= 0) {
        \\            while (done < (size_t)n) {
        \\                ssize_t r = read(fd, p + done, (size_t)n - done);
        \\                if (r < 0 && errno == EINTR) continue;
        \\                if (r <= 0) break;
        \\                done += (size_t)r;
        \\            }
        \\            close(fd);
        \\        }
        \\    }
        \\    if (done < (size_t)n) lir_trap();
        \\#else
        \\    int fd = open("/dev/urandom", O_RDONLY);
        \\    size_t done = 0;
        \\    if (fd >= 0) {
        \\        while (done < (size_t)n) {
        \\            ssize_t r = read(fd, p + done, (size_t)n - done);
        \\            if (r < 0 && errno == EINTR) continue;
        \\            if (r <= 0) break;
        \\            done += (size_t)r;
        \\        }
        \\        close(fd);
        \\    }
        \\    if (done < (size_t)n) lir_trap();
        \\#endif
        \\    return n;
        \\}
        \\static int64_t lir_random_bytes(uint64_t dst, int64_t n) {
        \\    if (n < 0) lir_trap();
        \\    if (n == 0) return 0;
        \\    lir_chk_ptr_n(dst, (size_t)n);
        \\    return lir_random_bytes_raw((uint8_t *)(uintptr_t)dst, n);
        \\}
        \\static uint64_t lir_random_u64(void) {
        \\    uint64_t r = 0;
        \\    lir_random_bytes_raw((uint8_t *)&r, 8);
        \\    return r;
        \\}
        \\static uint64_t lir_const_time_eq(uint64_t a, uint64_t b, int64_t n) {
        \\    if (n < 0) lir_trap();
        \\    if (n == 0) return 1ULL;
        \\    lir_chk_ptr_n(a, (size_t)n); lir_chk_ptr_n(b, (size_t)n);
        \\    const volatile uint8_t *pa = (const volatile uint8_t *)(uintptr_t)a;
        \\    const volatile uint8_t *pb = (const volatile uint8_t *)(uintptr_t)b;
        \\    uint8_t diff = 0;
        \\    for (int64_t i = 0; i < n; i++) diff |= pa[i] ^ pb[i];
        \\    return diff == 0 ? 1ULL : 0ULL;
        \\}
        \\static const uint32_t lir_sha256_k[64] = {
        \\    0x428a2f98u,0x71374491u,0xb5c0fbcfu,0xe9b5dba5u,0x3956c25bu,0x59f111f1u,0x923f82a4u,0xab1c5ed5u,
        \\    0xd807aa98u,0x12835b01u,0x243185beu,0x550c7dc3u,0x72be5d74u,0x80deb1feu,0x9bdc06a7u,0xc19bf174u,
        \\    0xe49b69c1u,0xefbe4786u,0x0fc19dc6u,0x240ca1ccu,0x2de92c6fu,0x4a7484aau,0x5cb0a9dcu,0x76f988dau,
        \\    0x983e5152u,0xa831c66du,0xb00327c8u,0xbf597fc7u,0xc6e00bf3u,0xd5a79147u,0x06ca6351u,0x14292967u,
        \\    0x27b70a85u,0x2e1b2138u,0x4d2c6dfcu,0x53380d13u,0x650a7354u,0x766a0abbu,0x81c2c92eu,0x92722c85u,
        \\    0xa2bfe8a1u,0xa81a664bu,0xc24b8b70u,0xc76c51a3u,0xd192e819u,0xd6990624u,0xf40e3585u,0x106aa070u,
        \\    0x19a4c116u,0x1e376c08u,0x2748774cu,0x34b0bcb5u,0x391c0cb3u,0x4ed8aa4au,0x5b9cca4fu,0x682e6ff3u,
        \\    0x748f82eeu,0x78a5636fu,0x84c87814u,0x8cc70208u,0x90befffau,0xa4506cebu,0xbef9a3f7u,0xc67178f2u,
        \\};
        \\#define LIR_ROR(x,n) (((uint32_t)(x)>>(n))|((uint32_t)(x)<<(32-(n))))
        \\#define LIR_SHA256_BLOCK(H, P) do { \
        \\    uint32_t w[64]; uint32_t a,b,c,d,e,f,g,hh; int i; \
        \\    for (i=0;i<16;i++) w[i]=((uint32_t)(P)[i*4]<<24)|((uint32_t)(P)[i*4+1]<<16)|((uint32_t)(P)[i*4+2]<<8)|(uint32_t)(P)[i*4+3]; \
        \\    for (i=16;i<64;i++){uint32_t x=w[i-15],y=w[i-2];uint32_t s0=LIR_ROR(x,7)^LIR_ROR(x,18)^(x>>3);uint32_t s1=LIR_ROR(y,17)^LIR_ROR(y,19)^(y>>10);w[i]=w[i-16]+s0+w[i-7]+s1;} \
        \\    a=(H)[0];b=(H)[1];c=(H)[2];d=(H)[3];e=(H)[4];f=(H)[5];g=(H)[6];hh=(H)[7]; \
        \\    for(i=0;i<64;i++){uint32_t S1=LIR_ROR(e,6)^LIR_ROR(e,11)^LIR_ROR(e,25);uint32_t ch=(e&f)^(~e&g);uint32_t t1=hh+S1+ch+lir_sha256_k[i]+w[i];uint32_t S0=LIR_ROR(a,2)^LIR_ROR(a,13)^LIR_ROR(a,22);uint32_t mj=(a&b)^(a&c)^(b&c);uint32_t t2=S0+mj;hh=g;g=f;f=e;e=d+t1;d=c;c=b;b=a;a=t1+t2;} \
        \\    (H)[0]+=a;(H)[1]+=b;(H)[2]+=c;(H)[3]+=d;(H)[4]+=e;(H)[5]+=f;(H)[6]+=g;(H)[7]+=hh; \
        \\} while (0)
        \\static void lir_sha256(const uint8_t *data, uint64_t len, uint8_t *out) {
        \\    uint32_t h[8] = {0x6a09e667u,0xbb67ae85u,0x3c6ef372u,0xa54ff53au,0x510e527fu,0x9b05688cu,0x1f83d9abu,0x5be0cd19u};
        \\    uint64_t idx = 0;
        \\    for (; idx + 64 <= len; idx += 64) LIR_SHA256_BLOCK(h, data + idx);
        \\    uint8_t tail[128]; uint64_t rem = len - idx; uint64_t bits = len * 8; int tl, i;
        \\    for (i = 0; i < 128; i++) tail[i] = 0;
        \\    for (uint64_t j = 0; j < rem; j++) tail[j] = data[idx + j];
        \\    tail[rem] = 0x80;
        \\    tl = rem >= 56 ? 128 : 64;
        \\    for (i = 0; i < 8; i++) tail[tl - 1 - i] = (uint8_t)(bits >> (i * 8));
        \\    for (int nb = 0; nb < tl; nb += 64) LIR_SHA256_BLOCK(h, tail + nb);
        \\    for (i = 0; i < 8; i++) { out[i*4]=(uint8_t)(h[i]>>24); out[i*4+1]=(uint8_t)(h[i]>>16); out[i*4+2]=(uint8_t)(h[i]>>8); out[i*4+3]=(uint8_t)h[i]; }
        \\}
        \\#undef LIR_ROR
        \\#undef LIR_SHA256_BLOCK
        \\static int64_t lir_term_size(void) {
        \\#if defined(__linux__) && defined(TIOCGWINSZ)
        \\    struct winsize ws = {24, 80, 0, 0};
        \\    if (ioctl(0, TIOCGWINSZ, &ws) == 0 && ws.ws_col > 0 && ws.ws_row > 0) {
        \\        return ((int64_t)ws.ws_row << 16) | (int64_t)ws.ws_col;
        \\    }
        \\#endif
        \\    return (24LL << 16) | 80LL;
        \\}
        \\static void lir_set_raw_mode(int64_t raw) {
        \\#if defined(__linux__) && defined(TCGETS) && defined(TCSETS)
        \\    struct termios t;
        \\    if (ioctl(0, TCGETS, &t) == 0) {
        \\        if (raw) { t.c_lflag &= ~(tcflag_t)(ECHO | ICANON); }
        \\        else { t.c_lflag |= (tcflag_t)(ECHO | ICANON); }
        \\        ioctl(0, TCSETS, &t);
        \\    }
        \\#else
        \\    (void)raw;
        \\#endif
        \\}
        \\static int64_t lir_read_key(void) {
        \\    unsigned char ch = 0;
        \\    ssize_t n = read(0, &ch, 1);
        \\    return n > 0 ? (int64_t)ch : -1LL;
        \\}
        \\static void lir_sleep_ms(int64_t ms) {
        \\    if (ms <= 0) return;
        \\#ifdef _WIN32
        \\    Sleep((DWORD)ms);
        \\#else
        \\    struct timespec ts; ts.tv_sec = ms / 1000; ts.tv_nsec = (ms % 1000) * 1000000L;
        \\    while (nanosleep(&ts, &ts) == -1 && errno == EINTR) {}
        \\#endif
        \\}
        \\static uint64_t lir_time_ns(void) {
        \\#ifdef _WIN32
        \\    LARGE_INTEGER freq, cnt; QueryPerformanceFrequency(&freq); QueryPerformanceCounter(&cnt);
        \\    return (uint64_t)((cnt.QuadPart * 1000000000LL) / (freq.QuadPart ? freq.QuadPart : 1));
        \\#else
        \\    struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts);
        \\    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
        \\#endif
        \\}
        \\static int64_t lir_open(uint64_t path, int64_t flags, int64_t mode) {
        \\    (void)lir_chk_cstr(path);
        \\    int f = 0;
        \\    int acc = (int)(flags & 3);
        \\    if (acc == 0) f = O_RDONLY; else if (acc == 1) f = O_WRONLY; else f = O_RDWR;
        \\    if (flags & 0x40) f |= O_CREAT;
        \\    if (flags & 0x200) f |= O_TRUNC;
        \\    if (flags & 0x400) f |= O_APPEND;
        \\#ifdef _WIN32
        \\    f |= _O_BINARY;
        \\    return (int64_t)_open((const char *)(uintptr_t)path, f, (int)mode);
        \\#else
        \\    return (int64_t)open((const char *)(uintptr_t)path, f, (mode_t)mode);
        \\#endif
        \\}
        \\static int64_t lir_read_fd(int64_t fd, uint64_t buf, int64_t n) {
        \\    if (n < 0) lir_trap();
        \\    if (n > 0) lir_chk_ptr_n(buf, (size_t)n);
        \\#ifdef _WIN32
        \\    return (int64_t)_read((int)fd, (void *)(uintptr_t)buf, (unsigned int)n);
        \\#else
        \\    return (int64_t)read((int)fd, (void *)(uintptr_t)buf, (size_t)n);
        \\#endif
        \\}
        \\static int64_t lir_write_fd(int64_t fd, uint64_t buf, int64_t n) {
        \\    if (n < 0) lir_trap();
        \\    if (n > 0) lir_chk_ptr_n(buf, (size_t)n);
        \\#ifdef _WIN32
        \\    return (int64_t)_write((int)fd, (const void *)(uintptr_t)buf, (unsigned int)n);
        \\#else
        \\    return (int64_t)write((int)fd, (const void *)(uintptr_t)buf, (size_t)n);
        \\#endif
        \\}
        \\static int64_t lir_close_fd(int64_t fd) {
        \\#ifdef _WIN32
        \\    return (int64_t)_close((int)fd);
        \\#else
        \\    return (int64_t)close((int)fd);
        \\#endif
        \\}
        \\// Positional read: stateless (does not move the shared file offset), so it
        \\// is safe to call concurrently from multiple threads on one fd. This is the
        \\// O(1) deep-offset primitive that PB-scale multi-shard streaming relies on.
        \\static int64_t lir_pread_fd(int64_t fd, uint64_t buf, int64_t n, int64_t off) {
        \\    if (n < 0 || off < 0) lir_trap();
        \\    if (n > 0) lir_chk_ptr_n(buf, (size_t)n);
        \\#ifdef _WIN32
        \\    if (_lseeki64((int)fd, (int64_t)off, SEEK_SET) < 0) return (int64_t)-1;
        \\    return (int64_t)_read((int)fd, (void *)(uintptr_t)buf, (unsigned int)n);
        \\#else
        \\    return (int64_t)pread((int)fd, (void *)(uintptr_t)buf, (size_t)n, (off_t)off);
        \\#endif
        \\}
        \\static int64_t lir_pwrite_fd(int64_t fd, uint64_t buf, int64_t n, int64_t off) {
        \\    if (n < 0 || off < 0) lir_trap();
        \\    if (n > 0) lir_chk_ptr_n(buf, (size_t)n);
        \\#ifdef _WIN32
        \\    if (_lseeki64((int)fd, (int64_t)off, SEEK_SET) < 0) return (int64_t)-1;
        \\    return (int64_t)_write((int)fd, (const void *)(uintptr_t)buf, (unsigned int)n);
        \\#else
        \\    return (int64_t)pwrite((int)fd, (const void *)(uintptr_t)buf, (size_t)n, (off_t)off);
        \\#endif
        \\}
        \\static int64_t lir_lseek_fd(int64_t fd, int64_t off, int64_t whence) {
        \\#ifdef _WIN32
        \\    return (int64_t)_lseeki64((int)fd, (int64_t)off, (int)whence);
        \\#else
        \\    return (int64_t)lseek((int)fd, (off_t)off, (int)whence);
        \\#endif
        \\}
        \\static int64_t lir_unlink_p(uint64_t path) {
        \\    (void)lir_chk_cstr(path);
        \\#ifdef _WIN32
        \\    return (int64_t)_unlink((const char *)(uintptr_t)path);
        \\#else
        \\    return (int64_t)unlink((const char *)(uintptr_t)path);
        \\#endif
        \\}
        \\static int64_t lir_mkdir_p(uint64_t path, int64_t mode) {
        \\    (void)lir_chk_cstr(path);
        \\#ifdef _WIN32
        \\    (void)mode;
        \\    return (int64_t)_mkdir((const char *)(uintptr_t)path);
        \\#else
        \\    return (int64_t)mkdir((const char *)(uintptr_t)path, (mode_t)mode);
        \\#endif
        \\}
        \\static int64_t lir_stat_p(uint64_t path) {
        \\    (void)lir_chk_cstr(path);
        \\#ifdef _WIN32
        \\    struct _stat64 st;
        \\    if (_stat64((const char *)(uintptr_t)path, &st) != 0) return -2;
        \\    return (int64_t)st.st_size;
        \\#else
        \\    struct stat st;
        \\    if (stat((const char *)(uintptr_t)path, &st) != 0) return -2;
        \\    return (int64_t)st.st_size;
        \\#endif
        \\}
        \\static int64_t lir_stat_buf(uint64_t path, uint64_t buf) {
        \\    (void)lir_chk_cstr(path);
        \\    lir_chk_ptr_n(buf, 144u);
        \\#ifdef _WIN32
        \\    struct _stat64 st;
        \\    if (_stat64((const char *)(uintptr_t)path, &st) != 0) return -2;
        \\    memset((void *)(uintptr_t)buf, 0, 144u);
        \\    int64_t sz = (int64_t)st.st_size;
        \\    memcpy((uint8_t *)(uintptr_t)buf + 48, &sz, 8);
        \\    return 0;
        \\#else
        \\    struct stat st;
        \\    if (stat((const char *)(uintptr_t)path, &st) != 0) return -2;
        \\    memset((void *)(uintptr_t)buf, 0, 144u);
        \\    int64_t sz = (int64_t)st.st_size;
        \\    memcpy((uint8_t *)(uintptr_t)buf + 48, &sz, 8);
        \\    return 0;
        \\#endif
        \\}
        \\
    );

    if (caps.has_net) {
        try w.writeAll(
            \\static void lir_net_init(void) {
            \\#ifdef _WIN32
            \\    static int inited = 0;
            \\    if (!inited) { WSADATA wd; WSAStartup(MAKEWORD(2, 2), &wd); inited = 1; }
            \\#endif
            \\}
            \\static int64_t lir_tcp_socket(void) {
            \\    lir_net_init();
            \\    return (int64_t)socket(AF_INET, SOCK_STREAM, 0);
            \\}
            \\static int64_t lir_tcp_listen(int64_t fd, int64_t port, int64_t bl) {
            \\    int one = 1;
            \\    setsockopt((int)fd, SOL_SOCKET, SO_REUSEADDR, (const char *)&one, sizeof(one));
            \\    struct sockaddr_in addr; memset(&addr, 0, sizeof(addr));
            \\    addr.sin_family = AF_INET;
            \\    addr.sin_port = htons((uint16_t)port);
            \\    addr.sin_addr.s_addr = INADDR_ANY;
            \\    if (bind((int)fd, (struct sockaddr *)&addr, sizeof(addr)) != 0) return -1;
            \\    if (bl <= 0) bl = 128;
            \\    return (int64_t)listen((int)fd, (int)bl);
            \\}
            \\static int64_t lir_tcp_accept(int64_t fd) {
            \\    return (int64_t)accept((int)fd, NULL, NULL);
            \\}
            \\static int64_t lir_tcp_connect(int64_t ip, int64_t port) {
            \\    int64_t fd = lir_tcp_socket();
            \\    if (fd < 0) return fd;
            \\    struct sockaddr_in addr; memset(&addr, 0, sizeof(addr));
            \\    addr.sin_family = AF_INET;
            \\    addr.sin_port = htons((uint16_t)port);
            \\    addr.sin_addr.s_addr = (uint32_t)ip;
            \\    if (connect((int)fd, (struct sockaddr *)&addr, sizeof(addr)) != 0) {
            \\#ifdef _WIN32
            \\        closesocket((SOCKET)fd);
            \\#else
            \\        close((int)fd);
            \\#endif
            \\        return -1;
            \\    }
            \\    return fd;
            \\}
            \\static int64_t lir_sock_send(int64_t fd, uint64_t buf, int64_t n) {
            \\    if (n < 0) lir_trap();
            \\    if (n > 0) lir_chk_ptr_n(buf, (size_t)n);
            \\    return (int64_t)send((int)fd, (const char *)(uintptr_t)buf, (int)n, 0);
            \\}
            \\static int64_t lir_sock_recv(int64_t fd, uint64_t buf, int64_t n) {
            \\    if (n < 0) lir_trap();
            \\    if (n > 0) lir_chk_ptr_n(buf, (size_t)n);
            \\    return (int64_t)recv((int)fd, (char *)(uintptr_t)buf, (int)n, 0);
            \\}
            \\
        );
    }

    if (caps.has_threads) {
        try w.writeAll(
            \\#if defined(_WIN32)
            \\typedef struct { CRITICAL_SECTION cs; CONDITION_VARIABLE not_empty; CONDITION_VARIABLE not_full; uint64_t *buf; int64_t cap, len, head, tail; int closed; } lir_chan_t;
            \\static uint64_t lir_mutex_create(void) { CRITICAL_SECTION *cs = (CRITICAL_SECTION *)calloc(1, sizeof(CRITICAL_SECTION)); if (!cs) lir_trap(); InitializeCriticalSection(cs); return (uint64_t)(uintptr_t)cs; }
            \\static void lir_mutex_lock(uint64_t h) { if (!h) lir_trap(); EnterCriticalSection((CRITICAL_SECTION *)(uintptr_t)h); }
            \\static void lir_mutex_unlock(uint64_t h) { if (!h) lir_trap(); LeaveCriticalSection((CRITICAL_SECTION *)(uintptr_t)h); }
            \\static uint64_t lir_chan_new(int64_t cap) {
            \\    if (cap < 1) cap = 1;
            \\    lir_chan_t *c = (lir_chan_t *)calloc(1, sizeof(lir_chan_t));
            \\    InitializeCriticalSection(&c->cs); InitializeConditionVariable(&c->not_empty); InitializeConditionVariable(&c->not_full);
            \\    c->cap = cap; c->buf = (uint64_t *)calloc((size_t)cap, 8);
            \\    return (uint64_t)(uintptr_t)c;
            \\}
            \\static void lir_chan_send(uint64_t h, uint64_t v) {
            \\    lir_chan_t *c = (lir_chan_t *)(uintptr_t)h;
            \\    EnterCriticalSection(&c->cs);
            \\    while (!c->closed && c->len >= c->cap) SleepConditionVariableCS(&c->not_full, &c->cs, INFINITE);
            \\    if (!c->closed) { c->buf[c->tail] = v; c->tail = (c->tail + 1) % c->cap; c->len++; WakeConditionVariable(&c->not_empty); }
            \\    LeaveCriticalSection(&c->cs);
            \\}
            \\static uint64_t lir_chan_recv(uint64_t h) {
            \\    lir_chan_t *c = (lir_chan_t *)(uintptr_t)h;
            \\    EnterCriticalSection(&c->cs);
            \\    while (!c->closed && c->len == 0) SleepConditionVariableCS(&c->not_empty, &c->cs, INFINITE);
            \\    uint64_t v = 0;
            \\    if (c->len > 0) { v = c->buf[c->head]; c->head = (c->head + 1) % c->cap; c->len--; WakeConditionVariable(&c->not_full); }
            \\    LeaveCriticalSection(&c->cs);
            \\    return v;
            \\}
            \\static void lir_chan_close(uint64_t h) {
            \\    lir_chan_t *c = (lir_chan_t *)(uintptr_t)h;
            \\    EnterCriticalSection(&c->cs); c->closed = 1; WakeAllConditionVariable(&c->not_empty); WakeAllConditionVariable(&c->not_full); LeaveCriticalSection(&c->cs);
            \\}
            \\typedef struct { HANDLE h; uint64_t (*fn)(uint64_t); uint64_t arg; uint64_t ret; } lir_th_t;
            \\static unsigned __stdcall lir_th_tramp(void *p) { lir_th_t *t = (lir_th_t *)p; t->ret = t->fn(t->arg); return 0; }
            \\static uint64_t lir_thread_create(uint64_t (*fn)(uint64_t), uint64_t arg) {
            \\    lir_th_t *t = (lir_th_t *)calloc(1, sizeof(lir_th_t)); t->fn = fn; t->arg = arg;
            \\    t->h = (HANDLE)_beginthreadex(NULL, 0, lir_th_tramp, t, 0, NULL);
            \\    return (uint64_t)(uintptr_t)t;
            \\}
            \\static uint64_t lir_thread_join(uint64_t h) {
            \\    lir_th_t *t = (lir_th_t *)(uintptr_t)h;
            \\    WaitForSingleObject(t->h, INFINITE); CloseHandle(t->h);
            \\    uint64_t r = t->ret; free(t); return r;
            \\}
            \\#elif defined(__wasi__)
            \\static uint64_t lir_mutex_create(void) { return 1ULL; }
            \\static void lir_mutex_lock(uint64_t h) { (void)h; }
            \\static void lir_mutex_unlock(uint64_t h) { (void)h; }
            \\static uint64_t lir_chan_new(int64_t c) { (void)c; lir_trap(); return 0; }
            \\static void lir_chan_send(uint64_t h, uint64_t v) { (void)h; (void)v; lir_trap(); }
            \\static uint64_t lir_chan_recv(uint64_t h) { (void)h; lir_trap(); return 0; }
            \\static void lir_chan_close(uint64_t h) { (void)h; }
            \\static uint64_t lir_thread_create(uint64_t (*fn)(uint64_t), uint64_t arg) { (void)fn; (void)arg; lir_trap(); return 0; }
            \\static uint64_t lir_thread_join(uint64_t h) { (void)h; lir_trap(); return 0; }
            \\#else
            \\typedef struct { pthread_mutex_t mu; pthread_cond_t ne, nf; uint64_t *buf; int64_t cap, len, head, tail; int closed; } lir_chan_t;
            \\static uint64_t lir_mutex_create(void) { pthread_mutex_t *m = (pthread_mutex_t *)calloc(1, sizeof(pthread_mutex_t)); if (!m) lir_trap(); pthread_mutex_init(m, NULL); return (uint64_t)(uintptr_t)m; }
            \\static void lir_mutex_lock(uint64_t h) { if (!h) lir_trap(); pthread_mutex_lock((pthread_mutex_t *)(uintptr_t)h); }
            \\static void lir_mutex_unlock(uint64_t h) { if (!h) lir_trap(); pthread_mutex_unlock((pthread_mutex_t *)(uintptr_t)h); }
            \\static uint64_t lir_chan_new(int64_t cap) {
            \\    if (cap < 1) cap = 1;
            \\    lir_chan_t *c = (lir_chan_t *)calloc(1, sizeof(lir_chan_t));
            \\    pthread_mutex_init(&c->mu, NULL); pthread_cond_init(&c->ne, NULL); pthread_cond_init(&c->nf, NULL);
            \\    c->cap = cap; c->buf = (uint64_t *)calloc((size_t)cap, 8);
            \\    return (uint64_t)(uintptr_t)c;
            \\}
            \\static void lir_chan_send(uint64_t h, uint64_t v) {
            \\    lir_chan_t *c = (lir_chan_t *)(uintptr_t)h;
            \\    pthread_mutex_lock(&c->mu);
            \\    while (!c->closed && c->len >= c->cap) pthread_cond_wait(&c->nf, &c->mu);
            \\    if (!c->closed) { c->buf[c->tail] = v; c->tail = (c->tail + 1) % c->cap; c->len++; pthread_cond_signal(&c->ne); }
            \\    pthread_mutex_unlock(&c->mu);
            \\}
            \\static uint64_t lir_chan_recv(uint64_t h) {
            \\    lir_chan_t *c = (lir_chan_t *)(uintptr_t)h;
            \\    pthread_mutex_lock(&c->mu);
            \\    while (!c->closed && c->len == 0) pthread_cond_wait(&c->ne, &c->mu);
            \\    uint64_t v = 0;
            \\    if (c->len > 0) { v = c->buf[c->head]; c->head = (c->head + 1) % c->cap; c->len--; pthread_cond_signal(&c->nf); }
            \\    pthread_mutex_unlock(&c->mu);
            \\    return v;
            \\}
            \\static void lir_chan_close(uint64_t h) {
            \\    lir_chan_t *c = (lir_chan_t *)(uintptr_t)h;
            \\    pthread_mutex_lock(&c->mu); c->closed = 1; pthread_cond_broadcast(&c->ne); pthread_cond_broadcast(&c->nf); pthread_mutex_unlock(&c->mu);
            \\}
            \\typedef struct { pthread_t pt; uint64_t (*fn)(uint64_t); uint64_t arg; uint64_t ret; } lir_th_t;
            \\static void *lir_th_tramp(void *p) { lir_th_t *t = (lir_th_t *)p; t->ret = t->fn(t->arg); return NULL; }
            \\static uint64_t lir_thread_create(uint64_t (*fn)(uint64_t), uint64_t arg) {
            \\    lir_th_t *t = (lir_th_t *)calloc(1, sizeof(lir_th_t)); t->fn = fn; t->arg = arg;
            \\    if (pthread_create(&t->pt, NULL, lir_th_tramp, t) != 0) lir_trap();
            \\    return (uint64_t)(uintptr_t)t;
            \\}
            \\static uint64_t lir_thread_join(uint64_t h) {
            \\    lir_th_t *t = (lir_th_t *)(uintptr_t)h;
            \\    pthread_join(t->pt, NULL); uint64_t r = t->ret; free(t); return r;
            \\}
            \\#endif
            \\
        );
    }

    // Interned read-only strings matching [uint64_t len][bytes][\0]
    var si: u32 = 0;
    while (si < module.string_count) : (si += 1) {
        const off = module.string_offsets[si];
        const len = module.string_lens[si];
        const s = module.strings[off..][0..len];
        try w.print("static const struct {{ uint64_t len; uint8_t data[{d}]; }} lir_rostr_{d} = {{ {d}ULL, {{", .{ len + 1, si, len });
        for (s) |b| try w.print("{d},", .{b});
        try w.writeAll("0} };\n");
    }

    // Forward declarations for all functions
    var main_fi: ?u32 = null;
    for (module.fns[0..module.fn_count], 0..) |*f, fi| {
        const fsrc = module.sourceFor(f.source_id, source);
        const fname = if (@as(usize, f.name_start) + @as(usize, f.name_len) <= fsrc.len)
            fsrc[f.name_start..][0..f.name_len]
        else
            "";
        if (util.eql(fname, "main")) main_fi = @intCast(fi);
        if (f.accel.is_extern) {
            // Real C prototype for the linker; the uint64 wrapper below is
            // what every Lir call site (direct, indirect, threaded) uses.
            const ret_ty = externCType(f.ret_tag, f.ret_elem_tag) orelse return error.UnsupportedExternSig;
            try w.print("extern {s} {s}(", .{ ret_ty, fname });
            if (f.param_count == 0) {
                try w.writeAll("void");
            } else {
                for (0..f.param_count) |pi| {
                    if (pi > 0) try w.writeAll(", ");
                    const pty = externCType(if (pi < f.param_tags.len) f.param_tags[pi] else ir.Tag.i64_t, if (pi < f.param_elem_tags.len) f.param_elem_tags[pi] else ir.Tag.none) orelse return error.UnsupportedExternSig;
                    if (std.mem.eql(u8, pty, "void")) return error.UnsupportedExternSig;
                    try w.writeAll(pty);
                }
            }
            try w.writeAll(");\n");
        }
        try w.print("static uint64_t lir_fn_{d}(", .{fi});
        if (f.param_count == 0) {
            try w.writeAll("void");
        } else {
            for (0..f.param_count) |pi| {
                if (pi > 0) try w.writeAll(", ");
                try w.print("uint64_t p{d}", .{pi});
            }
        }
        try w.writeAll(");\n");
    }

    // Thread 1-arg wrapper stubs for any 0-arg or 1-arg functions invoked via thread_create
    for (module.fns[0..module.fn_count], 0..) |*f, fi| {
        if (f.param_count == 0) {
            try w.print("static uint64_t lir_th_fn_{d}(uint64_t arg) {{ (void)arg; return lir_fn_{d}(); }}\n", .{ fi, fi });
        } else if (f.param_count == 1) {
            try w.print("static uint64_t lir_th_fn_{d}(uint64_t arg) {{ return lir_fn_{d}(arg); }}\n", .{ fi, fi });
        }
    }

    // Portable indirect-call dispatcher (CFI-safe & zero function-pointer cast UB on ARM64 macOS / Wasm)
    try w.print(
        \\static uint64_t lir_call_indirect(uint64_t handle, uint64_t a0, uint64_t a1, uint64_t a2, uint64_t a3, uint64_t a4, uint64_t a5, uint64_t a6, uint64_t a7) {{
        \\    (void)a0; (void)a1; (void)a2; (void)a3; (void)a4; (void)a5; (void)a6; (void)a7;
        \\    if (handle < 0xC0000000ULL) lir_trap();
        \\    uint64_t id = handle - 0xC0000000ULL;
        \\    switch (id) {{
        \\
    , .{});
    for (module.fns[0..module.fn_count], 0..) |*f, fi| {
        if (!caps.fn_addr_taken[fi]) continue;
        try w.print("        case {d}ULL: return lir_fn_{d}(", .{ fi, fi });
        for (0..f.param_count) |pi| {
            if (pi > 0) try w.writeAll(", ");
            try w.print("a{d}", .{pi});
        }
        try w.writeAll(");\n");
    }
    try w.writeAll("        default: lir_trap();\n    }\n}\n\n");

    // Emit function bodies
    for (module.fns[0..module.fn_count], 0..) |*f, fi| {
        if (f.accel.is_extern) {
            // Wrapper with the uniform uint64 signature every call site
            // already uses; converts per declared tags at the boundary.
            const fsrc = module.sourceFor(f.source_id, source);
            const fname = if (@as(usize, f.name_start) + @as(usize, f.name_len) <= fsrc.len)
                fsrc[f.name_start..][0..f.name_len]
            else
                return error.UnsupportedExternSig;
            try w.print("static uint64_t lir_fn_{d}(", .{fi});
            if (f.param_count == 0) {
                try w.writeAll("void");
            } else {
                for (0..f.param_count) |pi| {
                    if (pi > 0) try w.writeAll(", ");
                    try w.print("uint64_t p{d}", .{pi});
                }
            }
            try w.writeAll(") {\n");
            if (f.ret_tag == ir.Tag.void_t or f.ret_tag == ir.Tag.none) {
                try w.print("    {s}(", .{fname});
            } else {
                const ret_ty_name = externCType(f.ret_tag, f.ret_elem_tag) orelse return error.UnsupportedExternSig;
                try w.print("    {s} _r = {s}(", .{ ret_ty_name, fname });
            }
            for (0..f.param_count) |pi| {
                if (pi > 0) try w.writeAll(", ");
                try externArgCast(w, if (pi < f.param_tags.len) f.param_tags[pi] else ir.Tag.i64_t, if (pi < f.param_elem_tags.len) f.param_elem_tags[pi] else ir.Tag.none, @intCast(pi));
            }
            try w.writeAll(");\n");
            if (f.ret_tag == ir.Tag.void_t or f.ret_tag == ir.Tag.none) {
                try w.writeAll("    return 0;\n");
            } else {
                try w.writeAll("    return ");
                try externRetCast(w, f.ret_tag);
                try w.writeAll(";\n");
            }
            try w.writeAll("}\n");
            continue;
        }
        try w.print("static uint64_t lir_fn_{d}(", .{fi});
        if (f.param_count == 0) {
            try w.writeAll("void");
        } else {
            for (0..f.param_count) |pi| {
                if (pi > 0) try w.writeAll(", ");
                try w.print("uint64_t p{d}", .{pi});
            }
        }
        try w.writeAll(") {\n");
        const vreg_n = @max(@as(usize, f.vreg_count) + 2, 8);
        const loc_n = @max(@as(usize, f.total_locals) + 2, 4);
        try w.print("    uint64_t slot_mem[{d}]; memset(slot_mem, 0, sizeof(slot_mem));\n", .{loc_n});
        for (f.blocks[0..f.block_count], 0..) |*ab, abi| {
            for (ab.insts[0..ab.inst_count], 0..) |ainst, aii| {
                if (ainst.op == .alloca) {
                    const words: usize = @intCast((@max(ainst.imm, 8) + 7) >> 3);
                    try w.print("    uint64_t _alloca_{d}_{d}[{d}] = {{0}};\n", .{ abi, aii, words });
                }
            }
        }
        // Declare vregs cleanly
        try w.writeAll("    uint64_t ");
        for (0..vreg_n) |vi| {
            if (vi > 0) try w.writeAll(", ");
            try w.print("v{d} = 0", .{vi});
        }
        try w.writeAll(";\n    (void)v0;\n");
        for (0..f.param_count) |pi| {
            const slot = f.param_slots[pi];
            if (slot > 0) try w.print("    slot_mem[{d}] = p{d};\n", .{ slot - 1, pi });
        }

        for (f.blocks[0..f.block_count], 0..) |*b, bi| {
            try w.print("L_{d}:;\n", .{bi});
            for (b.insts[0..b.inst_count], 0..) |inst, ii| {
                if (inst.op == .phi or inst.op == .nop or inst.op == .struct_decl or inst.op == .module_import) continue;
                switch (inst.op) {
                    .const_int => {
                        if (inst.imm == std.math.minInt(i64)) {
                            try w.print("    v{d} = (uint64_t)INT64_MIN;\n", .{inst.dest});
                        } else {
                            try w.print("    v{d} = (uint64_t)({d}LL);\n", .{ inst.dest, inst.imm });
                        }
                    },
                    .const_str => try w.print("    v{d} = (uint64_t)(uintptr_t)&lir_rostr_{d}.data[0];\n", .{ inst.dest, inst.str_idx }),
                    .copy => try w.print("    v{d} = v{d};\n", .{ inst.dest, inst.src1 }),
                    .select => try w.print("    v{d} = (v{d} != 0) ? v{d} : v{d};\n", .{ inst.dest, inst.src1, inst.src2, if (inst.arg_count > 0) inst.args[0] else 0 }),
                    .load_local => try w.print("    v{d} = slot_mem[{d}];\n", .{ inst.dest, if (inst.slot > 0) inst.slot - 1 else 0 }),
                    .store_local => try w.print("    slot_mem[{d}] = v{d};\n", .{ if (inst.slot > 0) inst.slot - 1 else 0, inst.src1 }),
                    .addr_of => try w.print("    v{d} = (uint64_t)(uintptr_t)&slot_mem[{d}];\n", .{ inst.dest, if (inst.slot > 0) inst.slot - 1 else 0 }),
                    .alloca => try w.print("    memset(_alloca_{d}_{d}, 0, sizeof(_alloca_{d}_{d})); v{d} = (uint64_t)(uintptr_t)_alloca_{d}_{d};\n", .{ bi, ii, bi, ii, inst.dest, bi, ii }),
                    // `unchecked_access` is what bounds hoisting sets once it has
                    // proven the whole span a loop touches with one guard on the
                    // loop's entry edge (see BOUNDS-HOIST in kor/opt.zig). The
                    // builtins honoured the flag; these two did not, so every
                    // `*p` in a hoisted loop kept its per-access verifier and
                    // the pass bought nothing. Measured on the cross-entropy
                    // head's inner product: 246 us/position with the residual
                    // check, 49 us/position without, 19 us/position when the
                    // check cannot be elided and simply predicts.
                    // One inline verifier, no block: this is the shape the
                    // deferred index guard relies on.
                    .check_ptr => try w.print("    lir_chk_ptr_n(v{d}, {d}u);\n", .{ inst.args[0], @as(u64, @bitCast(inst.imm)) }),
                    // Branchless fixed-array bounds check: identical semantics
                    // to the native `cmp; jae .trap` + out-of-line `ud2`.
                    .bounds_check => try w.print("    if ((uint64_t)v{d} >= (uint64_t)v{d}) lir_trap();\n", .{ inst.src1, inst.src2 }),
                    // Region registration: the C runtime's record table is
                    // driven by malloc/free, and there is no `mmap` path here,
                    // so a hand-registered range is reported as accepted. The
                    // real directory protocol lives in the native runtime.
                    .register_region, .unregister_region => try w.print("    v{d} = (uint64_t)(v{d} != 0 && v{d} > 0);\n", .{ inst.dest, inst.args[0], inst.args[1] }),
                    // @gemm_f64 reference loop. `lir_gemm_f64_checked` is
                    // emitted once at the top of the translation unit and does
                    // the same validation the native kernel does, so all four
                    // backends agree on what traps.
                    .gemm_f64 => try w.print(
                        "    v{d} = lir_gemm_f64_checked((const double*)(uintptr_t)v{d}, (const double*)(uintptr_t)v{d}, (double*)(uintptr_t)v{d}, (int64_t)v{d}, (int64_t)v{d}, (int64_t)v{d}, (uint64_t)v{d});\n",
                        .{ inst.dest, inst.args[0], inst.args[1], inst.args[2], inst.args[3], inst.args[4], inst.args[5], inst.args[6] },
                    ),
                    // @vnni_dot_u8_i8: span-check both n-byte inputs, then the
                    // shared reference helper (portable C11; the host C
                    // compiler may or may not vectorize it to VNNI — the
                    // i32 wrapping result is identical either way).
                    .call_vnni_dot => try w.print(
                        "    {{ const uint8_t *x_ = (const uint8_t*)(uintptr_t)v{d}; const int8_t *w_ = (const int8_t*)(uintptr_t)v{d}; int64_t n_ = (int64_t)v{d}; if (n_ < 0) lir_trap(); if (n_ > 0) {{ lir_chk_ptr_n((uint64_t)(uintptr_t)x_, (size_t)n_); lir_chk_ptr_n((uint64_t)(uintptr_t)w_, (size_t)n_); }} v{d} = (uint64_t)lir_vnni_dot_u8_i8(x_, w_, n_); }}\n",
                        .{ inst.args[0], inst.args[1], inst.args[2], inst.dest },
                    ),
                    // @wgmma exists only as PTX; emitting a fabricated host
                    // fragment computation would be worse than refusing.
                    .call_wgmma_mma => return error.UnsupportedWgmma,
                    .call_cluster_sync, .call_dsmem_map, .call_dsmem_store_f32, .call_dsmem_load_f32 => return error.UnsupportedDsemem,
                    .ce_head_f64 => try w.print(
                        "    v{d} = lir_ce_head_f64_checked((const double*)(uintptr_t)v{d}, (const double*)(uintptr_t)v{d}, (const int64_t*)(uintptr_t)v{d}, (double*)(uintptr_t)v{d}, (double*)(uintptr_t)v{d}, (int64_t)v{d}, (uint64_t)v{d});\n",
                        .{ inst.dest, inst.args[0], inst.args[1], inst.args[2], inst.args[3], inst.args[4], inst.args[5], inst.args[6] },
                    ),
                    .swiglu_fwd_f64 => try w.print(
                        "    v{d} = lir_swiglu_fwd_checked((const double*)(uintptr_t)v{d}, (const double*)(uintptr_t)v{d}, (double*)(uintptr_t)v{d}, (int64_t)v{d});\n",
                        .{ inst.dest, inst.args[0], inst.args[1], inst.args[2], inst.args[3] },
                    ),
                    .swiglu_bwd_f64 => try w.print(
                        "    v{d} = lir_swiglu_bwd_checked((const double*)(uintptr_t)v{d}, (const double*)(uintptr_t)v{d}, (const double*)(uintptr_t)v{d}, (double*)(uintptr_t)v{d}, (double*)(uintptr_t)v{d}, (int64_t)v{d});\n",
                        .{ inst.dest, inst.args[0], inst.args[1], inst.args[2], inst.args[3], inst.args[4], inst.args[5] },
                    ),
                    .dwconv1d_fwd_f64 => try w.print(
                        "    v{d} = lir_dwconv1d_fwd_checked((const double*)(uintptr_t)v{d}, (const double*)(uintptr_t)v{d}, (double*)(uintptr_t)v{d}, (int64_t)v{d}, (int64_t)v{d}, (int64_t)v{d});\n",
                        .{ inst.dest, inst.args[0], inst.args[1], inst.args[2], inst.args[3], inst.args[4], inst.args[5] },
                    ),
                    .dwconv1d_bwd_f64 => try w.print(
                        "    v{d} = lir_dwconv1d_bwd_checked((const double*)(uintptr_t)v{d}, (const double*)(uintptr_t)v{d}, (const double*)(uintptr_t)v{d}, (double*)(uintptr_t)v{d}, (double*)(uintptr_t)v{d}, (int64_t)v{d}, (uint64_t)v{d});\n",
                        .{ inst.dest, inst.args[0], inst.args[1], inst.args[2], inst.args[3], inst.args[4], inst.args[5], inst.args[6] },
                    ),
                    .win_attn_fwd_f64 => try w.print(
                        "    v{d} = lir_win_attn_fwd_checked((const double*)(uintptr_t)v{d}, (const double*)(uintptr_t)v{d}, (const double*)(uintptr_t)v{d}, (double*)(uintptr_t)v{d}, (int64_t)v{d}, (uint64_t)v{d});\n",
                        .{ inst.dest, inst.args[0], inst.args[1], inst.args[2], inst.args[3], inst.args[4], inst.args[5] },
                    ),
                    .win_attn_bwd_f64 => try w.print(
                        "    v{d} = lir_win_attn_bwd_checked((const int64_t*)(uintptr_t)v{d}, (int64_t)v{d}, (uint64_t)v{d});\n",
                        .{ inst.dest, inst.args[0], inst.args[1], inst.args[2] },
                    ),
                    .deref_load, .load_mem => {
                        if (!inst.unchecked_access) try w.print("    lir_chk_ptr_n(v{d}, 8u);\n", .{inst.src1});
                        try w.print("    memcpy(&v{d}, (const void *)(uintptr_t)v{d}, 8);\n", .{ inst.dest, inst.src1 });
                    },
                    .deref_store, .store_mem => {
                        if (!inst.unchecked_access) try w.print("    lir_chk_ptr_n(v{d}, 8u);\n", .{inst.src1});
                        try w.print("    memcpy((void *)(uintptr_t)v{d}, &v{d}, 8);\n", .{ inst.src1, inst.src2 });
                    },
                    .field_access => try w.print("    if (v{d} > UINT64_MAX - {d}ULL) lir_trap(); lir_chk_ptr_n(v{d} + {d}ULL, 8u); memcpy(&v{d}, (const uint8_t *)(uintptr_t)v{d} + {d}, 8);\n", .{ inst.src1, inst.field_offset, inst.src1, inst.field_offset, inst.dest, inst.src1, inst.field_offset }),
                    .field_store => try w.print("    if (v{d} > UINT64_MAX - {d}ULL) lir_trap(); lir_chk_ptr_n(v{d} + {d}ULL, 8u); memcpy((uint8_t *)(uintptr_t)v{d} + {d}, &v{d}, 8);\n", .{ inst.src1, inst.field_offset, inst.src1, inst.field_offset, inst.src1, inst.field_offset, inst.src2 }),
                    .add => try w.print("    v{d} = v{d} + v{d};\n", .{ inst.dest, inst.src1, inst.src2 }),
                    .sub => try w.print("    v{d} = v{d} - v{d};\n", .{ inst.dest, inst.src1, inst.src2 }),
                    .mul => try w.print("    v{d} = v{d} * v{d};\n", .{ inst.dest, inst.src1, inst.src2 }),
                    .div => try w.print("    v{d} = (uint64_t)lir_div_i64((int64_t)v{d}, (int64_t)v{d});\n", .{ inst.dest, inst.src1, inst.src2 }),
                    .udiv => try w.print("    if (v{d} == 0) lir_trap(); v{d} = v{d} / v{d};\n", .{ inst.src2, inst.dest, inst.src1, inst.src2 }),
                    .mod => try w.print("    v{d} = (uint64_t)lir_mod_i64((int64_t)v{d}, (int64_t)v{d});\n", .{ inst.dest, inst.src1, inst.src2 }),
                    .umod => try w.print("    if (v{d} == 0) lir_trap(); v{d} = v{d} % v{d};\n", .{ inst.src2, inst.dest, inst.src1, inst.src2 }),
                    .shl => try w.print("    v{d} = lir_shl(v{d}, v{d});\n", .{ inst.dest, inst.src1, inst.src2 }),
                    .shr => try w.print("    v{d} = lir_shr(v{d}, v{d});\n", .{ inst.dest, inst.src1, inst.src2 }),
                    .ushr => try w.print("    v{d} = lir_ushr(v{d}, v{d});\n", .{ inst.dest, inst.src1, inst.src2 }),
                    .bit_and => try w.print("    v{d} = v{d} & v{d};\n", .{ inst.dest, inst.src1, inst.src2 }),
                    .bit_or => try w.print("    v{d} = v{d} | v{d};\n", .{ inst.dest, inst.src1, inst.src2 }),
                    .bit_xor => try w.print("    v{d} = v{d} ^ v{d};\n", .{ inst.dest, inst.src1, inst.src2 }),
                    .bit_not => try w.print("    v{d} = ~v{d};\n", .{ inst.dest, inst.src1 }),
                    .neg => try w.print("    v{d} = (uint64_t)(0ULL - v{d});\n", .{ inst.dest, inst.src1 }),
                    .logic_not => try w.print("    v{d} = (v{d} == 0ULL) ? 1ULL : 0ULL;\n", .{ inst.dest, inst.src1 }),
                    .sext8 => try w.print("    v{d} = (uint64_t)(int64_t)(int8_t)(uint8_t)v{d};\n", .{ inst.dest, inst.src1 }),
                    .sext16 => try w.print("    v{d} = (uint64_t)(int64_t)(int16_t)(uint16_t)v{d};\n", .{ inst.dest, inst.src1 }),
                    .sext32 => try w.print("    v{d} = (uint64_t)(int64_t)(int32_t)(uint32_t)v{d};\n", .{ inst.dest, inst.src1 }),
                    .zext8 => try w.print("    v{d} = v{d} & 0xFFULL;\n", .{ inst.dest, inst.src1 }),
                    .zext16 => try w.print("    v{d} = v{d} & 0xFFFFULL;\n", .{ inst.dest, inst.src1 }),
                    .zext32 => try w.print("    v{d} = v{d} & 0xFFFFFFFFULL;\n", .{ inst.dest, inst.src1 }),
                    .cmp_eq => try w.print("    v{d} = (v{d} == v{d}) ? 1ULL : 0ULL;\n", .{ inst.dest, inst.src1, inst.src2 }),
                    .cmp_ne => try w.print("    v{d} = (v{d} != v{d}) ? 1ULL : 0ULL;\n", .{ inst.dest, inst.src1, inst.src2 }),
                    .cmp_lt => try w.print("    v{d} = ((int64_t)v{d} < (int64_t)v{d}) ? 1ULL : 0ULL;\n", .{ inst.dest, inst.src1, inst.src2 }),
                    .cmp_le => try w.print("    v{d} = ((int64_t)v{d} <= (int64_t)v{d}) ? 1ULL : 0ULL;\n", .{ inst.dest, inst.src1, inst.src2 }),
                    .cmp_gt => try w.print("    v{d} = ((int64_t)v{d} > (int64_t)v{d}) ? 1ULL : 0ULL;\n", .{ inst.dest, inst.src1, inst.src2 }),
                    .cmp_ge => try w.print("    v{d} = ((int64_t)v{d} >= (int64_t)v{d}) ? 1ULL : 0ULL;\n", .{ inst.dest, inst.src1, inst.src2 }),
                    .ucmp_lt => try w.print("    v{d} = (v{d} < v{d}) ? 1ULL : 0ULL;\n", .{ inst.dest, inst.src1, inst.src2 }),
                    .ucmp_le => try w.print("    v{d} = (v{d} <= v{d}) ? 1ULL : 0ULL;\n", .{ inst.dest, inst.src1, inst.src2 }),
                    .ucmp_gt => try w.print("    v{d} = (v{d} > v{d}) ? 1ULL : 0ULL;\n", .{ inst.dest, inst.src1, inst.src2 }),
                    .ucmp_ge => try w.print("    v{d} = (v{d} >= v{d}) ? 1ULL : 0ULL;\n", .{ inst.dest, inst.src1, inst.src2 }),
                    .fadd => try w.print("    v{d} = lir_d2u(lir_u2d(v{d}) + lir_u2d(v{d}));\n", .{ inst.dest, inst.src1, inst.src2 }),
                    .fmadd => try w.print("    v{d} = lir_d2u(fma(lir_u2d(v{d}), lir_u2d(v{d}), lir_u2d(v{d})));\n", .{ inst.dest, inst.src1, inst.src2, inst.imm }),
                    .fsub => try w.print("    v{d} = lir_d2u(lir_u2d(v{d}) - lir_u2d(v{d}));\n", .{ inst.dest, inst.src1, inst.src2 }),
                    .fmul => try w.print("    v{d} = lir_d2u(lir_u2d(v{d}) * lir_u2d(v{d}));\n", .{ inst.dest, inst.src1, inst.src2 }),
                    .fdiv => try w.print("    v{d} = lir_d2u(lir_u2d(v{d}) / lir_u2d(v{d}));\n", .{ inst.dest, inst.src1, inst.src2 }),
                    .fneg => try w.print("    v{d} = lir_d2u(-lir_u2d(v{d}));\n", .{ inst.dest, inst.src1 }),
                    .fcmp_eq => try w.print("    v{d} = (lir_u2d(v{d}) == lir_u2d(v{d})) ? 1ULL : 0ULL;\n", .{ inst.dest, inst.src1, inst.src2 }),
                    .fcmp_ne => try w.print("    v{d} = (lir_u2d(v{d}) != lir_u2d(v{d})) ? 1ULL : 0ULL;\n", .{ inst.dest, inst.src1, inst.src2 }),
                    .fcmp_lt => try w.print("    v{d} = (lir_u2d(v{d}) < lir_u2d(v{d})) ? 1ULL : 0ULL;\n", .{ inst.dest, inst.src1, inst.src2 }),
                    .fcmp_le => try w.print("    v{d} = (lir_u2d(v{d}) <= lir_u2d(v{d})) ? 1ULL : 0ULL;\n", .{ inst.dest, inst.src1, inst.src2 }),
                    .fcmp_gt => try w.print("    v{d} = (lir_u2d(v{d}) > lir_u2d(v{d})) ? 1ULL : 0ULL;\n", .{ inst.dest, inst.src1, inst.src2 }),
                    .fcmp_ge => try w.print("    v{d} = (lir_u2d(v{d}) >= lir_u2d(v{d})) ? 1ULL : 0ULL;\n", .{ inst.dest, inst.src1, inst.src2 }),
                    .itof => try w.print("    v{d} = lir_d2u((double)(int64_t)v{d});\n", .{ inst.dest, inst.src1 }),
                    .uitof => try w.print("    v{d} = lir_d2u((double)(uint64_t)v{d});\n", .{ inst.dest, inst.src1 }),
                    // Bit reinterpretation via memcpy, which is the defined way
                    // to do it in C and compiles to a single mov.
                    .f64_to_bits => try w.print("    do {{ double _b = lir_u2d(v{d}); memcpy(&v{d}, &_b, 8); }} while (0);\n", .{ inst.args[0], inst.dest }),
                    .f64_from_bits => try w.print("    do {{ double _b; memcpy(&_b, &v{d}, 8); v{d} = lir_d2u(_b); }} while (0);\n", .{ inst.args[0], inst.dest }),
                    .ftoi => try w.print("    do {{ double _df = lir_u2d(v{d}); if (isnan(_df) || _df < -9223372036854775808.0 || _df >= 9223372036854775808.0) lir_trap(); v{d} = (uint64_t)(int64_t)_df; }} while (0);\n", .{ inst.src1, inst.dest }),
                    .ftou => try w.print("    do {{ double _df = lir_u2d(v{d}); if (isnan(_df) || _df < 0.0 || _df >= 18446744073709551616.0) lir_trap(); v{d} = (uint64_t)_df; }} while (0);\n", .{ inst.src1, inst.dest }),
                    .f64_to_f32 => try w.print("    v{d} = lir_f2u((float)lir_u2d(v{d}));\n", .{ inst.dest, inst.src1 }),
                    .f32_to_f64 => try w.print("    v{d} = lir_d2u((double)lir_u2f(v{d}));\n", .{ inst.dest, inst.src1 }),
                    .jump => {
                        try emitEdgePhis(w, f, @intCast(bi), inst.target_block);
                        try w.print("    goto L_{d};\n", .{inst.target_block});
                    },
                    .cond_jump => {
                        try w.print("    if (v{d} != 0ULL) {{\n", .{inst.src1});
                        try emitEdgePhis(w, f, @intCast(bi), inst.target_block);
                        try w.print("        goto L_{d};\n    }} else {{\n", .{inst.target_block});
                        try emitEdgePhis(w, f, @intCast(bi), inst.alt_block);
                        try w.print("        goto L_{d};\n    }}\n", .{inst.alt_block});
                    },
                    .ret => try w.print("    return v{d};\n", .{inst.src1}),
                    .unreachable_trap => try w.writeAll("    lir_trap();\n"),
                    .fn_addr => try w.print("    v{d} = 0xC0000000ULL + {d}ULL;\n", .{ inst.dest, inst.callee_fn_idx }),
                    .call => {
                        const target_fi: u32 = if (inst.callee_fn_idx >= 0) @intCast(inst.callee_fn_idx) else blk_fi: {
                            const csrc = module.sourceFor(inst.fn_source_id, source);
                            const cname = csrc[inst.fn_name_start..][0..inst.fn_name_len];
                            var found: u32 = 0;
                            for (module.fns[0..module.fn_count], 0..) |*cf, ci| {
                                const cfsrc = module.sourceFor(cf.source_id, source);
                                const cfn = cfsrc[cf.name_start..][0..cf.name_len];
                                if (util.eql(cfn, cname)) {
                                    found = @intCast(ci);
                                    break;
                                }
                            }
                            break :blk_fi found;
                        };
                        if (inst.dest != 0) try w.print("    v{d} = ", .{inst.dest}) else try w.writeAll("    (void)");
                        try w.print("lir_fn_{d}(", .{target_fi});
                        const callee_p = module.fns[target_fi].param_count;
                        for (0..callee_p) |ai| {
                            if (ai > 0) try w.writeAll(", ");
                            if (ai < inst.arg_count) try w.print("v{d}", .{inst.args[ai]}) else try w.writeAll("0ULL");
                        }
                        try w.writeAll(");\n");
                    },
                    .call_indirect => {
                        if (inst.dest != 0) try w.print("    v{d} = ", .{inst.dest}) else try w.writeAll("    (void)");
                        try w.print("lir_call_indirect(v{d}", .{inst.src1});
                        for (0..8) |ai| {
                            if (ai < inst.arg_count) try w.print(", v{d}", .{inst.args[ai]}) else try w.writeAll(", 0ULL");
                        }
                        try w.writeAll(");\n");
                    },
                    .call_print => try w.print("    lir_print_str(v{d}, stdout, 0);\n", .{inst.args[0]}),
                    .call_println => try w.print("    lir_print_str(v{d}, stdout, 1);\n", .{inst.args[0]}),
                    .call_print_int => try w.print("    printf(\"%lld\\n\", (long long)(int64_t)v{d}); fflush(stdout);\n", .{inst.args[0]}),
                    .call_print_float => try w.print("    do {{ uint64_t _fs = lir_float_to_str(v{d}); fwrite((const void *)(uintptr_t)_fs, 1, (size_t)lir_str_len(_fs), stdout); fflush(stdout); lir_free(_fs); }} while (0);\n", .{inst.args[0]}),
                    .call_println_float => try w.print("    do {{ uint64_t _fs = lir_float_to_str(v{d}); fwrite((const void *)(uintptr_t)_fs, 1, (size_t)lir_str_len(_fs), stdout); putchar('\\n'); fflush(stdout); lir_free(_fs); }} while (0);\n", .{inst.args[0]}),
                    .call_printptr => try w.print("    printf(\"%lld\\n\", (long long)(int64_t)v{d}); fflush(stdout);\n", .{inst.args[0]}),
                    .call_float_to_string => try w.print("    v{d} = lir_float_to_str(v{d});\n", .{ inst.dest, inst.args[0] }),
                    .call_string_to_float => try w.print("    v{d} = lir_str_to_float(v{d});\n", .{ inst.dest, inst.args[0] }),
                    .call_sqrt => try w.print("    v{d} = lir_d2u(sqrt(lir_u2d(v{d})));\n", .{ inst.dest, inst.args[0] }),
                    .call_fmin => try w.print("    v{d} = lir_d2u(fmin(lir_u2d(v{d}), lir_u2d(v{d})));\n", .{ inst.dest, inst.args[0], inst.args[1] }),
                    .call_fmax => try w.print("    v{d} = lir_d2u(fmax(lir_u2d(v{d}), lir_u2d(v{d})));\n", .{ inst.dest, inst.args[0], inst.args[1] }),
                    .call_vec_axpy => {
                        if (inst.imm == 5) {
                            try w.print("    {{ double *d_ = (double*)(uintptr_t)v{d}; const double *a_ = (const double*)(uintptr_t)v{d}; const double *b_ = (const double*)(uintptr_t)v{d}; int64_t n_ = (int64_t)v{d}; if (n_ > 0) {{ if ((uint64_t)n_ > SIZE_MAX / 8u) lir_trap(); lir_chk_ptr_n((uint64_t)(uintptr_t)d_, (size_t)n_ * 8u); lir_chk_ptr_n((uint64_t)(uintptr_t)a_, (size_t)n_ * 8u); lir_chk_ptr_n((uint64_t)(uintptr_t)b_, (size_t)n_ * 8u); }} for (int64_t i_=0;i_<n_;i_++) d_[i_] = a_[i_] + b_[i_]; v{d} = 0; }}\n", .{ inst.args[0], inst.args[1], inst.args[2], inst.args[3], inst.dest });
                        } else if (inst.imm == 4) {
                            try w.print("    {{ double *d_ = (double*)(uintptr_t)v{d}; const double *x_ = (const double*)(uintptr_t)v{d}; double a_ = lir_u2d(v{d}); double b_ = lir_u2d(v{d}); int64_t n_ = (int64_t)v{d}; if (n_ > 0) {{ if ((uint64_t)n_ > SIZE_MAX / 8u) lir_trap(); lir_chk_ptr_n((uint64_t)(uintptr_t)d_, (size_t)n_ * 8u); lir_chk_ptr_n((uint64_t)(uintptr_t)x_, (size_t)n_ * 8u); }} for (int64_t i_=0;i_<n_;i_++) {{ double p_ = a_ * x_[i_]; p_ = p_ * b_; d_[i_] = d_[i_] + p_; }} v{d} = 0; }}\n", .{ inst.args[0], inst.args[2], inst.args[1], inst.args[3], inst.args[4], inst.dest });
                        } else {
                            try w.print("    {{ double *d_ = (double*)(uintptr_t)v{d}; const double *x_ = (const double*)(uintptr_t)v{d}; double a_ = lir_u2d(v{d}); int64_t n_ = (int64_t)v{d}; if (n_ > 0) {{ if ((uint64_t)n_ > SIZE_MAX / 8u) lir_trap(); lir_chk_ptr_n((uint64_t)(uintptr_t)d_, (size_t)n_ * 8u); lir_chk_ptr_n((uint64_t)(uintptr_t)x_, (size_t)n_ * 8u); }} for (int64_t i_=0;i_<n_;i_++) d_[i_] += a_ * x_[i_]; v{d} = 0; }}\n", .{ inst.args[0], inst.args[2], inst.args[1], inst.args[3], inst.dest });
                        }
                    },
                    .call_vec_dot => {
                        if (inst.imm == 3) {
                            try w.print("    {{ const double *a_ = (const double*)(uintptr_t)v{d}; const double *b_ = (const double*)(uintptr_t)v{d}; double scale_ = lir_u2d(v{d}); int64_t n_ = (int64_t)v{d}; double s_=0.0; if (n_ > 0) {{ if ((uint64_t)n_ > SIZE_MAX / 8u) lir_trap(); lir_chk_ptr_n((uint64_t)(uintptr_t)a_, (size_t)n_ * 8u); lir_chk_ptr_n((uint64_t)(uintptr_t)b_, (size_t)n_ * 8u); }} for (int64_t i_=0;i_<n_;i_++) s_ += (scale_ * a_[i_]) * b_[i_]; v{d} = lir_d2u(s_); }}\n", .{ inst.args[0], inst.args[1], inst.args[2], inst.args[3], inst.dest });
                        } else {
                            try w.print("    {{ const double *a_ = (const double*)(uintptr_t)v{d}; const double *b_ = (const double*)(uintptr_t)v{d}; int64_t n_ = (int64_t)v{d}; double s_=0.0; if (n_ > 0) {{ if ((uint64_t)n_ > SIZE_MAX / 8u) lir_trap(); lir_chk_ptr_n((uint64_t)(uintptr_t)a_, (size_t)n_ * 8u); lir_chk_ptr_n((uint64_t)(uintptr_t)b_, (size_t)n_ * 8u); }} for (int64_t i_=0;i_<n_;i_++) s_ += a_[i_] * b_[i_]; v{d} = lir_d2u(s_); }}\n", .{ inst.args[0], inst.args[1], inst.args[2], inst.dest });
                        }
                    },
                    .call_vec_exp_sum => {
                        const exp_fi: u32 = if (inst.callee_fn_idx >= 0) @intCast(inst.callee_fn_idx) else 0;
                        try w.print("    {{ const double *s_ = (const double*)(uintptr_t)v{d}; double *d_ = (double*)(uintptr_t)v{d}; double shift_ = lir_u2d(v{d}); int64_t n_ = (int64_t)v{d}; double total_ = 0.0; if (n_ > 0) {{ if ((uint64_t)n_ > SIZE_MAX / 8u) lir_trap(); lir_chk_ptr_n((uint64_t)(uintptr_t)s_, (size_t)n_ * 8u); lir_chk_ptr_n((uint64_t)(uintptr_t)d_, (size_t)n_ * 8u); }} for (int64_t i_=0;i_<n_;i_++) {{ double e_ = lir_u2d(lir_fn_{d}(lir_d2u(s_[i_] - shift_))); d_[i_] = e_; total_ += e_; }} v{d} = lir_d2u(total_); }}\n", .{ inst.args[0], inst.args[1], inst.args[2], inst.args[3], exp_fi, inst.dest });
                    },
                    .call_fabs => try w.print("    v{d} = lir_d2u(fabs(lir_u2d(v{d})));\n", .{ inst.dest, inst.args[0] }),
                    .call_floor => try w.print("    v{d} = lir_d2u(floor(lir_u2d(v{d})));\n", .{ inst.dest, inst.args[0] }),
                    .call_ceil => try w.print("    v{d} = lir_d2u(ceil(lir_u2d(v{d})));\n", .{ inst.dest, inst.args[0] }),
                    .call_round => try w.print("    v{d} = lir_d2u(round(lir_u2d(v{d})));\n", .{ inst.dest, inst.args[0] }),
                    .call_sin => try w.print("    v{d} = lir_d2u(sin(lir_u2d(v{d})));\n", .{ inst.dest, inst.args[0] }),
                    .call_cos => try w.print("    v{d} = lir_d2u(cos(lir_u2d(v{d})));\n", .{ inst.dest, inst.args[0] }),
                    .call_popcount => try w.print("    v{d} = lir_popcount(v{d});\n", .{ inst.dest, inst.args[0] }),
                    .call_clz => try w.print("    v{d} = lir_clz(v{d});\n", .{ inst.dest, inst.args[0] }),
                    .call_ctz => try w.print("    v{d} = lir_ctz(v{d});\n", .{ inst.dest, inst.args[0] }),
                    .call_bswap => try w.print("    v{d} = lir_bswap(v{d});\n", .{ inst.dest, inst.args[0] }),
                    .call_atomic_add => try w.print("    lir_chk_ptr_n(v{d}, 8u); v{d} = __sync_fetch_and_add((int64_t *)(uintptr_t)v{d}, (int64_t)v{d});\n", .{ inst.args[0], inst.dest, inst.args[0], inst.args[1] }),
                    .call_atomic_cas => try w.print("    lir_chk_ptr_n(v{d}, 8u); v{d} = __sync_bool_compare_and_swap((uint64_t *)(uintptr_t)v{d}, v{d}, v{d}) ? 1ULL : 0ULL;\n", .{ inst.args[0], inst.dest, inst.args[0], inst.args[1], inst.args[2] }),
                    .call_malloc => try w.print("    v{d} = lir_malloc((int64_t)v{d});\n", .{ inst.dest, inst.args[0] }),
                    .call_free => try w.print("    lir_free(v{d});\n", .{inst.args[0]}),
                    .call_ptr_add => try w.print("    v{d} = v{d} + v{d};\n", .{ inst.dest, inst.args[0], inst.args[1] }),
                    .call_read_byte => if (inst.unchecked_access)
                        try w.print("    v{d} = (uint64_t)*(const uint8_t *)(uintptr_t)v{d};\n", .{ inst.dest, inst.args[0] })
                    else
                        try w.print("    lir_chk_ptr_n(v{d}, 1u); v{d} = (uint64_t)*(const uint8_t *)(uintptr_t)v{d};\n", .{ inst.args[0], inst.dest, inst.args[0] }),
                    .call_write_byte => if (inst.unchecked_access)
                        try w.print("    *(uint8_t *)(uintptr_t)v{d} = (uint8_t)v{d};\n", .{ inst.args[0], inst.args[1] })
                    else
                        try w.print("    lir_chk_ptr_n(v{d}, 1u); *(uint8_t *)(uintptr_t)v{d} = (uint8_t)v{d};\n", .{ inst.args[0], inst.args[0], inst.args[1] }),
                    .call_read_u32 => if (inst.unchecked_access)
                        try w.print("    do {{ uint32_t _t; memcpy(&_t, (const void *)(uintptr_t)v{d}, 4); v{d} = _t; }} while (0);\n", .{ inst.args[0], inst.dest })
                    else
                        try w.print("    do {{ lir_chk_ptr_n(v{d}, 4u); uint32_t _t; memcpy(&_t, (const void *)(uintptr_t)v{d}, 4); v{d} = _t; }} while (0);\n", .{ inst.args[0], inst.args[0], inst.dest }),
                    .call_write_u32 => if (inst.unchecked_access)
                        try w.print("    do {{ uint32_t _t = (uint32_t)v{d}; memcpy((void *)(uintptr_t)v{d}, &_t, 4); }} while (0);\n", .{ inst.args[1], inst.args[0] })
                    else
                        try w.print("    do {{ lir_chk_ptr_n(v{d}, 4u); uint32_t _t = (uint32_t)v{d}; memcpy((void *)(uintptr_t)v{d}, &_t, 4); }} while (0);\n", .{ inst.args[0], inst.args[1], inst.args[0] }),
                    // One span guard for a whole loop: the hoisting pass proved
                    // every access it unchecks lies in [start, start+len), so
                    // this is the same proof the per-access lir_chk_ptr_n calls
                    // make, once instead of per access. arg_count == 2 means the
                    // length is a runtime value (a bound the compiler could not
                    // fold); otherwise the immediate carries it.
                    .bounds_hoist_guard => if (inst.arg_count >= 2)
                        try w.print("    lir_chk_ptr_n(v{d}, (size_t)(uint64_t)v{d}); /* span guard */\n", .{ inst.args[0], inst.args[1] })
                    else
                        try w.print("    lir_chk_ptr_n(v{d}, (size_t){d}u); /* span guard */\n", .{ inst.args[0], @as(u64, @bitCast(inst.imm)) }),
                    .call_read_u64 => if (inst.unchecked_access)
                        try w.print("    memcpy(&v{d}, (const void *)(uintptr_t)v{d}, 8);\n", .{ inst.dest, inst.args[0] })
                    else
                        try w.print("    lir_chk_ptr_n(v{d}, 8u); memcpy(&v{d}, (const void *)(uintptr_t)v{d}, 8);\n", .{ inst.args[0], inst.dest, inst.args[0] }),
                    .call_write_u64 => if (inst.unchecked_access)
                        try w.print("    memcpy((void *)(uintptr_t)v{d}, &v{d}, 8);\n", .{ inst.args[0], inst.args[1] })
                    else
                        try w.print("    lir_chk_ptr_n(v{d}, 8u); memcpy((void *)(uintptr_t)v{d}, &v{d}, 8);\n", .{ inst.args[0], inst.args[0], inst.args[1] }),
                    .call_memcpy => try w.print("    if ((int64_t)v{d} < 0) lir_trap(); if (v{d} > 0) {{ lir_chk_ptr_n(v{d}, (size_t)v{d}); lir_chk_ptr_n(v{d}, (size_t)v{d}); memmove((void *)(uintptr_t)v{d}, (const void *)(uintptr_t)v{d}, (size_t)v{d}); }} v{d} = v{d};\n", .{ inst.args[2], inst.args[2], inst.args[0], inst.args[2], inst.args[1], inst.args[2], inst.args[0], inst.args[1], inst.args[2], inst.dest, inst.args[0] }),
                    .call_memset => try w.print("    if ((int64_t)v{d} < 0) lir_trap(); if (v{d} > 0) {{ lir_chk_ptr_n(v{d}, (size_t)v{d}); memset((void *)(uintptr_t)v{d}, (int)v{d}, (size_t)v{d}); }} v{d} = v{d};\n", .{ inst.args[2], inst.args[2], inst.args[0], inst.args[2], inst.args[0], inst.args[1], inst.args[2], inst.dest, inst.args[0] }),
                    .call_secure_zero => try w.print("    if ((int64_t)v{d} < 0) lir_trap(); if (v{d} > 0) {{ lir_chk_ptr_n(v{d}, (size_t)v{d}); lir_secure_zero_mem((void *)(uintptr_t)v{d}, (size_t)v{d}); }}\n", .{ inst.args[1], inst.args[1], inst.args[0], inst.args[1], inst.args[0], inst.args[1] }),
                    .call_const_time_eq => try w.print("    v{d} = lir_const_time_eq(v{d}, v{d}, (int64_t)v{d});\n", .{ inst.dest, inst.args[0], inst.args[1], inst.args[2] }),
                    .call_sha256 => try w.print("    if ((int64_t)v{d} < 0) lir_trap(); lir_chk_ptr_n(v{d}, (size_t)v{d}); lir_chk_ptr_n(v{d}, 32u); lir_sha256((const uint8_t *)(uintptr_t)v{d}, (uint64_t)v{d}, (uint8_t *)(uintptr_t)v{d});\n", .{ inst.args[1], inst.args[0], inst.args[1], inst.args[2], inst.args[0], inst.args[1], inst.args[2] }),
                    .call_checked_add => try w.print("    v{d} = (uint64_t)lir_checked_add((int64_t)v{d}, (int64_t)v{d});\n", .{ inst.dest, inst.args[0], inst.args[1] }),
                    .call_checked_sub => try w.print("    v{d} = (uint64_t)lir_checked_sub((int64_t)v{d}, (int64_t)v{d});\n", .{ inst.dest, inst.args[0], inst.args[1] }),
                    .call_checked_mul => try w.print("    v{d} = (uint64_t)lir_checked_mul((int64_t)v{d}, (int64_t)v{d});\n", .{ inst.dest, inst.args[0], inst.args[1] }),
                    .call_random_u64 => try w.print("    v{d} = lir_random_u64();\n", .{inst.dest}),
                    .call_random_bytes => try w.print("    v{d} = (uint64_t)lir_random_bytes(v{d}, (int64_t)v{d});\n", .{ inst.dest, inst.args[0], inst.args[1] }),
                    .call_assert => try w.print("    if (v{d} == 0ULL) {{ fprintf(stderr, \"assertion failed\\n\"); lir_trap(); }}\n", .{inst.args[0]}),
                    .call_assert_eq => try w.print("    if (v{d} != v{d}) {{ fprintf(stderr, \"assert_eq failed\\n\"); lir_trap(); }}\n", .{ inst.args[0], inst.args[1] }),
                    .call_panic => try w.print("    lir_print_str(v{d}, stderr, 1); lir_trap();\n", .{inst.args[0]}),
                    .call_exit => try w.print("    exit((int)v{d});\n", .{inst.args[0]}),
                    .call_string_len => try w.print("    v{d} = lir_str_len(v{d});\n", .{ inst.dest, inst.args[0] }),
                    .call_string_new => try w.print("    v{d} = lir_str_new(v{d}, (int64_t)v{d}, {d});\n", .{ inst.dest, inst.args[0], if (inst.arg_count >= 2) inst.args[1] else 0, @as(u8, @intFromBool(inst.arg_count >= 2)) }),
                    .call_string_sub => try w.print("    v{d} = lir_str_sub(v{d}, (int64_t)v{d}, (int64_t)v{d}, 0);\n", .{ inst.dest, inst.args[0], inst.args[1], inst.args[2] }),
                    .call_string_slice => try w.print("    v{d} = lir_str_sub(v{d}, (int64_t)v{d}, (int64_t)v{d}, 1);\n", .{ inst.dest, inst.args[0], inst.args[1], inst.args[2] }),
                    .call_string_char_at => try w.print("    v{d} = (uint64_t)lir_str_char_at(v{d}, (int64_t)v{d});\n", .{ inst.dest, inst.args[0], inst.args[1] }),
                    .call_string_eq => try w.print("    v{d} = lir_str_eq(v{d}, v{d});\n", .{ inst.dest, inst.args[0], inst.args[1] }),
                    .call_string_concat => try w.print("    v{d} = lir_str_concat(v{d}, v{d});\n", .{ inst.dest, inst.args[0], inst.args[1] }),
                    .call_string_split => try w.print("    v{d} = lir_str_split(v{d}, v{d});\n", .{ inst.dest, inst.args[0], inst.args[1] }),
                    .call_int_to_string => try w.print("    v{d} = lir_int_to_str((int64_t)v{d});\n", .{ inst.dest, inst.args[0] }),
                    .call_string_to_int => try w.print("    v{d} = (uint64_t)lir_str_to_int(v{d});\n", .{ inst.dest, inst.args[0] }),
                    .call_array_new => try w.print("    v{d} = lir_array_new((int64_t)v{d});\n", .{ inst.dest, inst.args[0] }),
                    .call_array_push => try w.print("    lir_array_push(v{d}, v{d});\n", .{ inst.args[0], inst.args[1] }),
                    .call_array_get => try w.print("    v{d} = lir_array_get(v{d}, (int64_t)v{d});\n", .{ inst.dest, inst.args[0], inst.args[1] }),
                    .call_array_set => {
                        if (inst.dest != 0) try w.print("    v{d} = ", .{inst.dest}) else try w.writeAll("    (void)");
                        try w.print("lir_array_set(v{d}, (int64_t)v{d}, v{d});\n", .{ inst.args[0], inst.args[1], inst.args[2] });
                    },
                    .call_array_len => try w.print("    v{d} = (uint64_t)lir_array_len(v{d});\n", .{ inst.dest, inst.args[0] }),
                    .call_array_free => try w.print("    lir_array_free(v{d});\n", .{inst.args[0]}),
                    .call_map_new => if (inst.arg_count >= 1)
                        try w.print("    v{d} = lir_map_new(v{d});\n", .{ inst.dest, inst.args[0] })
                    else
                        try w.print("    v{d} = lir_map_new(0ULL);\n", .{inst.dest}),
                    .call_map_set => try w.print("    lir_map_set(v{d}, v{d}, v{d});\n", .{ inst.args[0], inst.args[1], inst.args[2] }),
                    .call_map_get => try w.print("    v{d} = lir_map_get(v{d}, v{d});\n", .{ inst.dest, inst.args[0], inst.args[1] }),
                    .call_map_has => try w.print("    v{d} = lir_map_has(v{d}, v{d});\n", .{ inst.dest, inst.args[0], inst.args[1] }),
                    .call_map_del => try w.print("    v{d} = lir_map_del(v{d}, v{d});\n", .{ inst.dest, inst.args[0], inst.args[1] }),
                    .call_map_len => try w.print("    lir_chk_ptr_n(v{d}, sizeof(lir_map_t)); v{d} = (uint64_t)((lir_map_t *)(uintptr_t)v{d})->len;\n", .{ inst.args[0], inst.dest, inst.args[0] }),
                    .call_map_free => try w.print("    lir_map_free(v{d});\n", .{inst.args[0]}),
                    .call_chan_new => if (inst.arg_count >= 1)
                        try w.print("    v{d} = lir_chan_new((int64_t)v{d});\n", .{ inst.dest, inst.args[0] })
                    else
                        try w.print("    v{d} = lir_chan_new(1);\n", .{inst.dest}),
                    .call_chan_send => try w.print("    lir_chan_send(v{d}, v{d});\n", .{ inst.args[0], inst.args[1] }),
                    .call_chan_recv => try w.print("    v{d} = lir_chan_recv(v{d});\n", .{ inst.dest, inst.args[0] }),
                    .call_chan_close => try w.print("    lir_chan_close(v{d});\n", .{inst.args[0]}),
                    .call_mutex_create => try w.print("    v{d} = lir_mutex_create();\n", .{inst.dest}),
                    .call_mutex_lock => try w.print("    lir_mutex_lock(v{d});\n", .{inst.args[0]}),
                    .call_mutex_unlock => try w.print("    lir_mutex_unlock(v{d});\n", .{inst.args[0]}),
                    .call_thread_create => {
                        const csrc = module.sourceFor(inst.fn_source_id, source);
                        const cname = csrc[inst.fn_name_start..][0..inst.fn_name_len];
                        var t_fi: u32 = 0;
                        for (module.fns[0..module.fn_count], 0..) |*cf, ci| {
                            const cfsrc = module.sourceFor(cf.source_id, source);
                            const cfn = cfsrc[cf.name_start..][0..cf.name_len];
                            if (util.eql(cfn, cname)) {
                                t_fi = @intCast(ci);
                                break;
                            }
                        }
                        try w.print("    v{d} = lir_thread_create(lir_th_fn_{d}, v{d});\n", .{ inst.dest, t_fi, inst.args[1] });
                    },
                    .call_thread_join => try w.print("    v{d} = lir_thread_join(v{d});\n", .{ inst.dest, inst.args[0] }),
                    .call_argc => try w.print("    v{d} = (uint64_t)lir_g_argc;\n", .{inst.dest}),
                    .call_argv => try w.print("    do {{ int64_t _ai = (int64_t)v{d}; if (_ai < 0 || _ai >= lir_g_argc) lir_trap(); v{d} = lir_str_alloc_bytes(lir_g_argv[(int)_ai], strlen(lir_g_argv[(int)_ai])); }} while (0);\n", .{ inst.args[0], inst.dest }),
                    .call_getenv => try w.print("    do {{ size_t _kl = (size_t)lir_str_len(v{d}); const char *_ev = NULL; if (_kl > 0) {{ (void)lir_chk_cstr(v{d}); _ev = getenv((const char *)(uintptr_t)v{d}); }} v{d} = _ev ? lir_str_alloc_bytes(_ev, strlen(_ev)) : lir_str_alloc_bytes(\"\", 0); }} while (0);\n", .{ inst.args[0], inst.args[0], inst.args[0], inst.dest }),
                    .call_sleep_ms => try w.print("    lir_sleep_ms((int64_t)v{d}); v{d} = 0ULL;\n", .{ inst.args[0], inst.dest }),
                    .call_time_ns => try w.print("    v{d} = lir_time_ns();\n", .{inst.dest}),
                    .call_work_item_id => try w.print("    v{d} = 0UL;\n", .{inst.dest}),
                    .call_local_id => try w.print("    v{d} = 0UL;\n", .{inst.dest}),
                    .call_group_id => try w.print("    v{d} = 0UL;\n", .{inst.dest}),
                    .call_barrier => try w.print("    v{d} = 0UL;\n", .{inst.dest}),
                    .call_open => try w.print("    v{d} = (uint64_t)lir_open(v{d}, (int64_t)v{d}, (int64_t)v{d});\n", .{ inst.dest, inst.args[0], inst.args[1], if (inst.arg_count >= 3) inst.args[2] else 0 }),
                    .call_read => try w.print("    v{d} = (uint64_t)lir_read_fd((int64_t)v{d}, v{d}, (int64_t)v{d});\n", .{ inst.dest, inst.args[0], inst.args[1], inst.args[2] }),
                    .call_write => try w.print("    v{d} = (uint64_t)lir_write_fd((int64_t)v{d}, v{d}, (int64_t)v{d});\n", .{ inst.dest, inst.args[0], inst.args[1], inst.args[2] }),
                    .call_pread => try w.print("    v{d} = (uint64_t)lir_pread_fd((int64_t)v{d}, v{d}, (int64_t)v{d}, (int64_t)v{d});\n", .{ inst.dest, inst.args[0], inst.args[1], inst.args[2], inst.args[3] }),
                    .call_pwrite => try w.print("    v{d} = (uint64_t)lir_pwrite_fd((int64_t)v{d}, v{d}, (int64_t)v{d}, (int64_t)v{d});\n", .{ inst.dest, inst.args[0], inst.args[1], inst.args[2], inst.args[3] }),
                    .call_lseek => try w.print("    v{d} = (uint64_t)lir_lseek_fd((int64_t)v{d}, (int64_t)v{d}, (int64_t)v{d});\n", .{ inst.dest, inst.args[0], inst.args[1], inst.args[2] }),
                    .call_close => try w.print("    v{d} = (uint64_t)lir_close_fd((int64_t)v{d});\n", .{ inst.dest, inst.args[0] }),
                    .call_unlink => try w.print("    v{d} = (uint64_t)lir_unlink_p(v{d});\n", .{ inst.dest, inst.args[0] }),
                    .call_mkdir => try w.print("    v{d} = (uint64_t)lir_mkdir_p(v{d}, (int64_t)v{d});\n", .{ inst.dest, inst.args[0], inst.args[1] }),
                    .call_stat => if (inst.arg_count >= 2)
                        try w.print("    v{d} = (uint64_t)lir_stat_buf(v{d}, v{d});\n", .{ inst.dest, inst.args[0], inst.args[1] })
                    else
                        try w.print("    v{d} = (uint64_t)lir_stat_p(v{d});\n", .{ inst.dest, inst.args[0] }),
                    .call_getpid => try w.print("#if defined(_WIN32)\n    v{d} = (uint64_t)_getpid();\n#elif defined(__wasi__)\n    v{d} = 1ULL;\n#else\n    v{d} = (uint64_t)getpid();\n#endif\n", .{ inst.dest, inst.dest, inst.dest }),
                    .call_getppid => try w.print("#if defined(_WIN32) || defined(__wasi__)\n    v{d} = 1ULL;\n#else\n    v{d} = (uint64_t)getppid();\n#endif\n", .{ inst.dest, inst.dest }),
                    .call_getuid => try w.print("#if defined(_WIN32) || defined(__wasi__)\n    v{d} = 0ULL;\n#else\n    v{d} = (uint64_t)getuid();\n#endif\n", .{ inst.dest, inst.dest }),
                    .call_term_size => try w.print("    v{d} = (uint64_t)lir_term_size();\n", .{inst.dest}),
                    .call_set_raw_mode => try w.print("    lir_set_raw_mode((int64_t)v{d});\n", .{inst.args[0]}),
                    .call_read_key => try w.print("    v{d} = (uint64_t)lir_read_key();\n", .{inst.dest}),
                    .call_tcp_socket => try w.print("    v{d} = (uint64_t)lir_tcp_socket();\n", .{inst.dest}),
                    .call_tcp_listen => try w.print("    v{d} = (uint64_t)lir_tcp_listen((int64_t)v{d}, (int64_t)v{d}, (int64_t)v{d});\n", .{ inst.dest, inst.args[0], inst.args[1], inst.args[2] }),
                    .call_tcp_accept => try w.print("    v{d} = (uint64_t)lir_tcp_accept((int64_t)v{d});\n", .{ inst.dest, inst.args[0] }),
                    .call_tcp_connect => try w.print("    v{d} = (uint64_t)lir_tcp_connect((int64_t)v{d}, (int64_t)v{d});\n", .{ inst.dest, inst.args[0], inst.args[1] }),
                    .call_sock_send => try w.print("    v{d} = (uint64_t)lir_sock_send((int64_t)v{d}, v{d}, (int64_t)v{d});\n", .{ inst.dest, inst.args[0], inst.args[1], inst.args[2] }),
                    .call_sock_recv => try w.print("    v{d} = (uint64_t)lir_sock_recv((int64_t)v{d}, v{d}, (int64_t)v{d});\n", .{ inst.dest, inst.args[0], inst.args[1], inst.args[2] }),
                    .call_syscall => try w.print("    v{d} = (uint64_t)(-38LL);\n", .{inst.dest}),
                    else => try w.writeAll("    lir_trap();\n"),
                }
            }
        }
        try w.writeAll("    return 0ULL;\n}\n\n");
    }

    const mfi = main_fi orelse return error.MissingMain;
    try w.print(
        \\int main(int argc, char **argv) {{
        \\    lir_g_argc = argc;
        \\    lir_g_argv = argv;
        \\    lir_heap_secret = lir_random_u64() | 1ULL;
        \\    return (int)(int64_t)lir_fn_{d}();
        \\}}
        \\
    , .{mfi});
    _ = target;
    return try aw.toOwnedSlice();
}

fn findZigExe(alloc: std.mem.Allocator) ?[]const u8 {
    if (util.getEnv("LIR_ZIG")) |z| {
        if (z.len > 0) {
            const copy = alloc.dupe(u8, z) catch return null;
            return copy;
        }
    }
    // No environment map (unit-test builds never run main): let the OS
    // resolve "zig" against the real process environment.
    if (util.getEnv("PATH") == null) return alloc.dupe(u8, "zig") catch null;
    // Check PATH for "zig"
    if (util.getEnv("PATH")) |path_env0| {
        const path_env: []u8 = alloc.dupe(u8, path_env0) catch return null;
        defer alloc.free(path_env);
        const sep: u8 = if (@import("builtin").os.tag == .windows) ';' else ':';
        var it = std.mem.splitScalar(u8, path_env, sep);
        while (it.next()) |dir| {
            if (dir.len == 0) continue;
            const exe_name = if (@import("builtin").os.tag == .windows) "zig.exe" else "zig";
            const full = std.fs.path.join(alloc, &.{ dir, exe_name }) catch continue;
            std.Io.Dir.cwd().access(util.io(), full, .{}) catch {
                alloc.free(full);
                continue;
            };
            return full;
        }
    }
    return null;
}

fn findHostCC(alloc: std.mem.Allocator) ?[]const u8 {
    if (util.getEnv("CC")) |cc_env| {
        if (cc_env.len > 0) {
            const copy = alloc.dupe(u8, cc_env) catch return null;
            return copy;
        }
    }
    // No environment map (unit-test builds never run main): let the OS
    // resolve the standard name against the real process environment.
    const path_env = alloc.dupe(u8, util.getEnv("PATH") orelse return alloc.dupe(u8, "cc") catch null) catch return null;
    defer alloc.free(path_env);
    const sep: u8 = if (@import("builtin").os.tag == .windows) ';' else ':';
    const candidates = if (@import("builtin").os.tag == .windows)
        [_][]const u8{ "clang.exe", "gcc.exe", "cc.exe" }
    else
        [_][]const u8{ "cc", "clang", "gcc" };
    for (candidates) |cand| {
        var it = std.mem.splitScalar(u8, path_env, sep);
        while (it.next()) |dir| {
            if (dir.len == 0) continue;
            const full = std.fs.path.join(alloc, &.{ dir, cand }) catch continue;
            std.Io.Dir.cwd().access(util.io(), full, .{}) catch {
                alloc.free(full);
                continue;
            };
            return full;
        }
    }
    return null;
}

pub fn compileCWithToolchain(
    alloc: std.mem.Allocator,
    c_source: []const u8,
    target: Target,
    has_net: bool,
    has_threads: bool,
) ![]u8 {
    var tdir_buf: [256]u8 = undefined;
    const tdir = util.getTempDir(&tdir_buf);
    const id = util.randomU64();
    const pid = util.sysGetPid();

    const c_path = try std.fmt.allocPrint(alloc, "{s}/lir_c_{d}_{x}.c", .{ tdir, pid, id });
    defer {
        std.Io.Dir.cwd().deleteFile(util.io(), c_path) catch {};
        alloc.free(c_path);
    }
    const bin_path = try std.fmt.allocPrint(alloc, "{s}/lir_c_{d}_{x}{s}", .{ tdir, pid, id, target.exeSuffix() });
    defer {
        std.Io.Dir.cwd().deleteFile(util.io(), bin_path) catch {};
        alloc.free(bin_path);
    }

    if (!util.writeFileAtomic(c_path, c_source, 0o600)) return error.CCompileFailed;

    var argv = std.ArrayListUnmanaged([]const u8).empty;
    defer argv.deinit(alloc);

    // For host targets, prefer the platform C compiler: it links against the system libc directly
    // and typically finishes in seconds, while `zig cc` has to unpack its own sysroot and compile
    // libc shims (8-10x slower on this codebase, and slow enough to hit tool timeouts on the
    // phase-10 translation unit). `zig cc` stays the cross-compiler and the fallback when no host
    // compiler exists.
    const host_cc = if (target.isHost()) findHostCC(alloc) else null;
    defer if (host_cc) |hc| alloc.free(hc);
    const zig_exe = if (host_cc == null) findZigExe(alloc) else null;
    defer if (zig_exe) |ze| alloc.free(ze);

    if (host_cc) |hc| {
        try argv.append(alloc, hc);
    } else if (zig_exe) |ze| {
        try argv.append(alloc, ze);
        try argv.append(alloc, "cc");
        try argv.append(alloc, "-target");
        try argv.append(alloc, target.zigTriple());
    } else if (!target.isHost()) {
        // A host `cc` can only produce host binaries; silently emitting a host
        // binary for a cross target would be a miscompile.
        return error.CrossCompilerNotFound;
    } else {
        return error.CCompilerNotFound;
    }

    try argv.append(alloc, "-std=c11");
    try argv.append(alloc, "-O3");
    try argv.append(alloc, "-fno-math-errno");
    if (target.isHost() and target.os != .wasi) {
        try argv.append(alloc, "-march=native");
    }
    if (target.os != .wasi and target.os != .windows) {
        try argv.append(alloc, "-fstack-protector-strong");
        try argv.append(alloc, "-D_FORTIFY_SOURCE=2");
    }
    if (target.os == .linux) {
        try argv.append(alloc, "-fPIE");
        try argv.append(alloc, "-pie");
        try argv.append(alloc, "-Wl,-z,relro,-z,now");
        try argv.append(alloc, "-Wl,-z,noexecstack");
    }
    try argv.append(alloc, "-w");
    try argv.append(alloc, c_path);
    try argv.append(alloc, "-o");
    try argv.append(alloc, bin_path);
    if (target.os != .windows) {
        try argv.append(alloc, "-lm");
        if (has_threads and target.os != .wasi and target.os != .macos) {
            try argv.append(alloc, "-lpthread");
        }
    } else if (has_net) {
        try argv.append(alloc, "-lws2_32");
    }

    const run_res = std.process.run(alloc, util.io(), .{
        .argv = argv.items,
        .environ_map = util.environRef(),
    }) catch return error.CCompilerNotFound;
    defer alloc.free(run_res.stdout);
    defer alloc.free(run_res.stderr);

    switch (run_res.term) {
        .exited => |code| if (code != 0) {
            if (run_res.stderr.len > 0) util.printErr(run_res.stderr);
            return error.CCompileFailed;
        },
        else => return error.CCompileFailed,
    }

    return std.Io.Dir.cwd().readFileAlloc(util.io(), bin_path, alloc, .limited(64 * 1024 * 1024)) catch return error.CCompileFailed;
}

pub fn compileToBinary(alloc: std.mem.Allocator, module: *const IRModule, source: []const u8, target: Target) ![]u8 {
    const caps = scanCapabilities(module);
    const c_src = try emitC(alloc, module, source, target);
    defer alloc.free(c_src);
    return compileCWithToolchain(alloc, c_src, target, caps.has_net, caps.has_threads);
}
