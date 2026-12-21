// ════════════════════════════════════════════════════════════════════════════
// INTERMEDIATE REPRESENTATION — Platform-independent IR between AST and codegen
// ════════════════════════════════════════════════════════════════════════════

const std = @import("std");
const util = @import("../util.zig");
const eql = util.eql;

fn stringHash(bytes: []const u8) u64 {
    var hash: u64 = 14695981039346656037;
    for (bytes) |byte| hash = (hash ^ byte) *% 1099511628211;
    return hash;
}

/// IR instruction opcodes
pub const IROp = enum {
    // Constants, copies & locals
    const_int, // dest = imm
    const_str, // dest = string ptr (rodata, [ptr-8] holds len)
    copy, // dest = src1
    phi, // dest = phi(args[0..arg_count] from phi_blocks[0..arg_count])
    load_local, // dest = local[slot]
    store_local, // local[slot] = src1
    alloca, // dest = base address of local stack buffer starting at slot (imm bytes)
    // Arithmetic: dest = src1 OP src2
    add,
    sub,
    mul,
    div,
    udiv,
    mod,
    umod,
    shl,
    shr,
    ushr,
    // IEEE-754 floating-point arithmetic & casts (64-bit bits in vregs)
    fadd,
    fsub,
    fmul,
    fdiv,
    fmadd,
    fneg,
    fcmp_eq,
    fcmp_ne,
    fcmp_lt,
    fcmp_le,
    fcmp_gt,
    fcmp_ge,
    itof,
    uitof,
    ftoi,
    // Bit reinterpretation, not conversion: the 64 bits of an f64 read as an
    // i64 and back. Both are a single `movq` between an XMM register and a
    // GPR - no arithmetic, no memory traffic, no guard, no allocation.
    //
    // They exist because the alternative the model code was using is
    // `@malloc(8)` + `*p = x` + `@read_u64(p)` + `@free(p)`, i.e. a heap
    // allocation and a free per bitcast. Measured cost of that shape on the
    // pretrain barometer: see ai/noema_v3/reports/phase2_step2_alloc.md.
    f64_to_bits,
    f64_from_bits,
    ftou,
    f32_to_f64,
    f64_to_f32,
    // Width casts / extensions
    sext8,
    sext16,
    sext32,
    zext8,
    zext16,
    zext32,
    // Comparison: dest = src1 CMP src2 (result 0 or 1)
    cmp_eq,
    cmp_ne,
    cmp_lt,
    cmp_le,
    cmp_gt,
    cmp_ge,
    ucmp_lt,
    ucmp_le,
    ucmp_gt,
    ucmp_ge,
    // Bitwise
    bit_and,
    bit_or,
    bit_xor,
    bit_not,
    // Unary
    neg,
    logic_not,
    // Legacy compound logical/ternary placeholders (lowered in IRGen)
    logic_and,
    logic_or,
    ternary,
    select,
    // Control flow
    jump, // goto target_block
    cond_jump, // if src1 != 0 goto target_block else goto alt_block
    ret, // return src1
    unreachable_trap, // trap if control reaches a statically unreachable point
    // Calls & function pointers
    call, // dest = call name(args...)
    fn_addr, // dest = code address of callee_fn_idx
    call_indirect, // dest = call (*src1)(args...)
    // Builtins as first-class IR ops
    call_print,
    call_println,
    call_print_int,
    call_print_float,
    call_println_float,
    call_float_to_string,
    call_string_to_float,
    call_sqrt,
    call_fmin,
    call_fmax,
    call_vec_axpy,
    call_vec_dot,
    call_vec_exp_sum,
    call_fabs,
    call_floor,
    call_ceil,
    call_round,
    call_sin,
    call_cos,
    call_popcount,
    call_clz,
    call_ctz,
    call_bswap,
    call_atomic_add,
    call_atomic_cas,
    call_map_new,
    call_map_set,
    call_map_get,
    call_map_has,
    call_map_del,
    call_map_len,
    call_map_free,
    call_chan_new,
    call_chan_send,
    call_chan_recv,
    call_chan_close,
    call_assert,
    call_assert_eq,
    call_random_u64,
    call_random_bytes,
    call_secure_zero,
    call_const_time_eq,
    call_checked_add,
    call_checked_sub,
    call_checked_mul,
    call_getenv,
    call_sleep_ms,
    call_read_u32,
    call_write_u32,
    call_read_u64,
    call_write_u64,
    call_exit,
    call_panic,
    call_sizeof,
    call_syscall,
    call_memcpy,
    call_memset,
    /// @sha256(data: *u8, len: i64, out: *u8) -> void. Writes the 32-byte
    /// SHA-256 digest of data[0..len] to out[0..32]. args = {data, len, out}.
    call_sha256,
    call_printptr,
    call_malloc,
    call_free,
    call_ptr_add,
    // Bounds-hoist guard: args[0] = start address vreg; the length is `imm`
    // when arg_count == 1, or the runtime vreg args[1] when arg_count == 2.
    // Emitted only by the sound span hoist (Issue #2 Option A, see the
    // BOUNDS-HOIST section in kor/opt.zig), which proves every access it
    // unchecks lies inside [start, start+len). Backends lower it to the same
    // chunk verifier the per-access path uses (__lir_chk_ptr_n / lir_chk_ptr_n
    // / resolveSlice), so the range is checked once per loop entry instead of
    // once per access. The old heap-range form it replaces could not prove
    // that loop-varying accesses stay inside their chunk and is gone.
    bounds_hoist_guard,
    call_read_byte,
    call_write_byte,
    call_array_new,
    call_array_push,
    call_array_get,
    call_array_set,
    call_array_len,
    call_array_free,
    call_string_new,
    call_string_len,
    call_string_sub,
    call_string_slice,
    call_string_char_at,
    call_string_eq,
    call_string_concat,
    call_string_split,
    call_int_to_string,
    call_string_to_int,
    call_open,
    call_read,
    call_write,
    call_pread, // positional read: pread(fd, buf, count, offset) -> bytes read (stateless, thread-safe)
    call_pwrite, // positional write: pwrite(fd, buf, count, offset) -> bytes written
    call_lseek, // reposition: lseek(fd, offset, whence) -> new offset
    call_close,
    call_unlink,
    call_mkdir,
    call_stat,
    call_getpid,
    call_getppid,
    call_getuid,
    call_term_size,
    call_set_raw_mode,
    call_read_key,
    call_tcp_socket,
    call_tcp_listen,
    call_tcp_accept,
    call_tcp_connect,
    call_sock_send,
    call_sock_recv,
    call_thread_create,
    call_thread_join,
    call_mutex_create,
    call_mutex_lock,
    call_mutex_unlock,
    call_argc,
    call_argv,
    call_time_ns,
    call_work_item_id, // accelerator work-item / lane id; host backends return 0
    call_local_id, // accelerator local (work-group lane) id; host backends return 0
    call_group_id, // accelerator work-group id; host backends return 0
    call_barrier, // accelerator work-group barrier; host backends are a no-op
    // Struct
    struct_decl, // no-op at runtime
    field_access, // dest = *(src1 + field_offset)
    field_store, // *(src1 + field_offset) = src2
    // Pointer
    addr_of, // dest = address of local[slot]
    deref_load, // dest = *[src1]
    deref_store, // *[src1] = src2
    // Memory
    store_mem, // mem[src1] = src2
    load_mem, // dest = mem[src1]
    // Module import (no-op)
    module_import,
    // Inline address check. `check_ptr addr, width` verifies that the
    // `width` bytes at `addr` lie inside one live chunk and traps otherwise.
    // It exists so a bounds check does not have to be a branch: lowering a
    // check as `cond_jump ? body : trap` splits the loop body into one block
    // per access, and every live SSA value has to be spilled across those
    // edges, which is what kept plain arithmetic at 0.65 GFLOP/s where the
    // same code in C reaches 4.9. With this op the body stays a straight line
    // and the check is one compare and one predictable branch inside the
    // expression.
    check_ptr,
    // Branchless fixed-array bounds check. `bounds_check idx, len` traps with
    // `ud2` unless `idx < len` as unsigned, and falls through otherwise, in a
    // straight line: no edge, no new block, so it can sit inside a loop body
    // without splitting it.
    //
    // This exists because the obvious form, `cond_jump ? ok : trap`, is what
    // the allocator cannot survive: one block per array access and every live
    // value spilled across each edge. A historical training barometer showed
    // that converting the `[N]T` index guard to real control flow cost
    // 5.7x (12 974 -> 73 481 ms/step) with `bpb_last` unchanged - that is the
    // cost of the block split alone, not of the compare. `check_ptr` was
    // introduced for the same reason on the heap path and then never given a
    // native lowering, which is how the fixed-array guard silently became a
    // no-op. This op has a lowering from the start.
    bounds_check,
    // Runtime region directory registration, for buffers the process mapped
    // itself rather than got from `@malloc`: `io_uring` SQ/CQ rings, shared
    // memory, a preloaded shard mapped straight off the file.
    //
    // `register_region  base, len` -> `1` on success, `0` if the directory is
    // full or the range is invalid. `unregister_region base, len` -> `1` / `0`,
    // and it invalidates the hot chunk cache so a pointer into the unmapped
    // range traps on its next use instead of reading an unmapped page.
    //
    // Before this, a region could only enter the directory through the
    // allocator, so a hand-mapped buffer was invisible to every pointer check
    // and either had to bypass checking entirely or be over-allocated through
    // `@malloc` to be safe.
    register_region,
    unregister_region,
    // `gemm_f64 a, b, c, m, k, n, flags` -> `0`. Computes
    // C[m,n] = beta*C[m,n] + op(A) @ op(B) in f64 over row-major buffers.
    //
    // This is a memory-writing op (through `c`) that takes seven operands, so
    // it is registered as side-effecting and as a memory clobber: the
    // optimizer may not delete it, reorder a load across it, or forward a
    // value loaded before it to a load after it.
    //
    // flags bit 0 (GEMM_ACCUM): beta = 1.0, accumulate into C. Bit 1
    // (GEMM_TRANS_A): A is [k, m] row-major and is transposed. Bit 2
    // (GEMM_TRANS_B): B is [n, k] row-major and is transposed. Any other bit
    // traps. Negative m/k/n trap; m or n zero returns 0 without touching
    // memory; k zero degenerates to the beta scaling of C.
    //
    // It exists because the decoder's projections are 63 % of a training step
    // measured in scalar f64 GEMV form and the AVX2+FMA shape is ~10x faster.
    gemm_f64,
    // `ce_head_f64 h2, head, targets, dhead, dh2, n_pos, meta` -> f64 bits.
    // Fused cross-entropy head: forward softmax cross-entropy over n_pos rows
    // plus optional backward gradients.
    //
    // meta = v | d<<24 | backward<<48. h2 is [n_pos, d] f64, head is [d, v]
    // row-major f64 (head[i*v + j] is column j), targets is [n_pos] i64 class
    // indices. Returns the summed -log2(p_sym) as f64 bits. With the backward
    // bit set, dhead [d, v] receives sum_t h2[t,i]*(p_t - onehot_t) and dh2
    // [n_pos, d] receives the matching input gradients; dhead and dh2 must not
    // alias any input or each other (traps). Invalid meta (bits above 48, v==0
    // or d==0, v > 512, n_pos < 0) traps; n_pos == 0 returns +0.0 after
    // validation. An out-of-range target symbol has p = 0 and leaves the bits
    // unchanged for that row.
    //
    // Side-effecting like gemm_f64: it writes dhead/dh2 and must not be
    // reordered across loads or stores.
    ce_head_f64,
    // `swiglu_fwd_f64 g, u, out, n` -> 0 (i64).
    // out[i] = silu(g[i]) * u[i] for i in [0, n); silu(x) = x * sigmoid(x) with
    // the decoder's one-exp sigmoid (1/(1+exp(-|x|)) for x >= 0, e/(1+e) below).
    // n < 0 traps; n == 0 is a no-op after validation; any output must not
    // alias an input (traps).
    swiglu_fwd_f64,
    // `swiglu_bwd_f64 da, g, u, dg, du, n` -> 0 (i64).
    // dg[i] = da[i]*u[i]*sig(g[i])*(1 + g[i]*(1 - sig(g[i]))),
    // du[i] = da[i]*g[i]*sig(g[i]). dg/du must not alias any input or each
    // other (traps); n < 0 traps; n == 0 is a no-op after validation.
    swiglu_bwd_f64,
    // `dwconv1d_fwd_f64 x, w, out, t_len, d, win` -> 0 (i64).
    // Causal depthwise conv: out[t*d + c] = sum_{j<win} x[(t-win+1+j)*d + c]*
    // w[c*win + j], reading 0 for negative positions. x is [t_len, d], w is
    // [d, win], out is [t_len, d]. t_len < 0, d == 0, win == 0 or win > 64 traps.
    dwconv1d_fwd_f64,
    // `dwconv1d_bwd_f64 x, w, dout, dx, dw, t_len, packed` -> 0 (i64),
    // packed = d | (win << 32). dw[c*win + j] += sum_t x[(t-win+1+j)*d + c] *
    // dout[t*d + c] and dx[(t-win+1+j)*d + c] += dout[t*d + c] * w[c*win + j]
    // for positions >= 0 (the weight gradient accumulates into dw; dx accumulates
    // into dx). d == 0, win == 0, win > 64, bits above 48 of packed, or t_len < 0
    // traps. dx and dw must not alias any input or each other.
    dwconv1d_bwd_f64,
    // `win_attn_fwd_f64 q, k, v, out, t_len, dims` -> 0 (i64).
    // Causal sliding-window single-head attention with window `win`:
    // dims = d | (dqk << 16) | (win << 32). For each t, scores over
    // j in [max(0, t-win+1), t]: s = (q[t] . k[j]) / sqrt(dqk), a max-shifted
    // softmax, out[t] = sum_j p_j * v[j]. q,k are [t_len, dqk], v,out [t_len, d].
    // d == 0, dqk == 0, win == 0, win > 64, dims above 48 bits, or t_len < 0 traps.
    win_attn_fwd_f64,
    // `win_attn_bwd_f64 ptrs, t_len, dims` -> 0 (i64).
    // ptrs is a [7]i64 array in memory: q, k, v, datt, dq, dk, dv.
    // Recomputes the forward softmax per row, accumulates dv[j] += p_j * datt[t],
    // dp_j = datt[t] . v[j], ds_j = p_j * (dp_j - sum_c p_c dp_c),
    // dq[t] += ds_j * s * k[j], dk[j] += ds_j * s * q[t], with s = 1/sqrt(dqk).
    // Same dims validation as the forward; the gradient arrays must not alias
    // the inputs or each other.
    win_attn_bwd_f64,
    // `@vnni_dot_u8_i8(x, w, n)` -> i64 holding the exact i32 dot product
    // sum_i (u8)x[i] * (i8)w[i], i in [0, n). This is the instruction-level
    // contract of AVX-512_VNNI `vpdpbusd` (unsigned activations x signed
    // weights), without the instruction: signed Lir activations are carried
    // by the caller as x[i] + 128 in u8 lanes, and the caller subtracts the
    // precomputed row-sum compensation S_W[o] = 128 * sum_k w[o,k] itself
    // (see the vnni_dot feature in `lir lang`).
    //
    // n < 0 traps on every backend. The x/w spans [ptr, ptr+n) must be live
    // memory: the native emitter span-checks both before the kernel runs,
    // the VM faults through its checked readers, and the C/Wasm bodies rely
    // on their checked loads. The accumulation is i32 wrapping, matching the
    // hardware's per-dword accumulator exactly, so all four backends agree
    // bit for bit even when the true sum overflows i32.
    //
    // Side-effecting like gemm_f64: it reads memory the optimizer cannot see
    // through, so it may not be deleted, moved across a store, or have a
    // load forwarded across it.
    call_vnni_dot,
    // `@wgmma_m64n32k16_f32_f16(desc_a, desc_b, acc, scale_d)` -> 0 (i64).
    // One Hopper warpgroup MMA step in PTX form:
    // `wgmma.mma_async.sync.aligned.m64n32k16.f32.f16.f16` with .f32
    // accumulator fragment acc[0..16] (this thread's fragment, read and
    // written back), A/B core-matrix descriptors as opaque i64 descriptor
    // words, and scale_d a compile-time 0/1 (the PTX operand is an
    // immediate). NVPTX backend only: every host backend rejects the op at
    // compile time (error.UnsupportedWgmma) instead of guessing at fragment
    // layouts it cannot run, and the VM traps if it somehow executes one.
    call_wgmma_mma,
    // Hopper cluster / distributed shared memory (PTX sm_90a):
    //   @cluster_sync()                  -> barrier.cluster.arrive/wait
    //   @dsmem_map(addr, rank)           -> mapa.shared::cluster.u64
    //   @dsmem_store_f32(addr, value)
    //   @dsmem_load_f32(addr)
    // NVPTX backend only; host backends reject the module (error.UnsupportedDsemem)
    // and the VM traps instead of pretending to have a cluster.
    call_cluster_sync,
    call_dsmem_map,
    call_dsmem_store_f32,
    call_dsmem_load_f32,
    // Nop
    nop,

    pub fn isTerminator(self: IROp) bool {
        return switch (self) {
            .jump, .cond_jump, .ret, .unreachable_trap => true,
            else => false,
        };
    }

    pub fn hasSideEffects(self: IROp) bool {
        return switch (self) {
            .store_local,
            .jump,
            .cond_jump,
            .ret,
            .unreachable_trap,
            .call,
            .call_indirect,
            .call_print,
            .call_println,
            .call_print_int,
            .call_print_float,
            .call_println_float,
            .call_float_to_string,
            .call_string_to_float,
            .call_atomic_add,
            .call_atomic_cas,
            .call_map_new,
            .call_map_set,
            .call_map_get,
            .call_map_has,
            .call_map_del,
            .call_map_free,
            .call_chan_new,
            .call_chan_send,
            .call_chan_recv,
            .call_chan_close,
            .call_assert,
            .call_assert_eq,
            .check_ptr,
            .bounds_check,
            .register_region,
            .unregister_region,
            .gemm_f64,
            .call_vnni_dot,
            .call_wgmma_mma,
            .call_cluster_sync,
            .call_dsmem_map,
            .call_dsmem_store_f32,
            .call_dsmem_load_f32,
            .ce_head_f64,
            .swiglu_fwd_f64,
            .swiglu_bwd_f64,
            .dwconv1d_fwd_f64,
            .dwconv1d_bwd_f64,
            .win_attn_fwd_f64,
            .win_attn_bwd_f64,
            .call_random_u64,
            .call_random_bytes,
            .call_secure_zero,
            .call_const_time_eq,
            .call_checked_add,
            .call_checked_sub,
            .call_checked_mul,
            .call_getenv,
            .call_sleep_ms,
            .call_read_u32,
            .call_write_u32,
            .call_read_u64,
            .call_write_u64,
            .call_exit,
            .call_panic,
            .call_syscall,
            .call_vec_axpy,
            .call_vec_dot,
            .call_vec_exp_sum,
            .call_memcpy,
            .call_memset,
            .call_sha256,
            .call_printptr,
            .call_malloc,
            .call_free,
            .call_write_byte,
            .call_array_new,
            .call_array_push,
            .call_array_set,
            .call_array_free,
            .call_string_new,
            .call_string_sub,
            .call_string_slice,
            .call_string_concat,
            .call_string_split,
            .call_int_to_string,
            .call_open,
            .call_read,
            .call_write,
            .call_pread,
            .call_pwrite,
            .call_lseek,
            .call_close,
            .call_unlink,
            .call_mkdir,
            .call_stat,
            .call_getpid,
            .call_getppid,
            .call_getuid,
            .call_term_size,
            .call_set_raw_mode,
            .call_read_key,
            .call_tcp_socket,
            .call_tcp_listen,
            .call_tcp_accept,
            .call_tcp_connect,
            .call_sock_send,
            .call_sock_recv,
            .call_thread_create,
            .call_thread_join,
            .call_mutex_create,
            .call_mutex_lock,
            .call_mutex_unlock,
            .call_time_ns,
            .call_work_item_id,
            .call_local_id,
            .call_group_id,
            .call_barrier,
            .field_store,
            .deref_store,
            .store_mem,
            .div,
            .udiv,
            .mod,
            .umod,
            .load_mem,
            .deref_load,
            .field_access,
            .call_array_get,
            .call_read_byte,
            .call_string_char_at,
            => true,
            else => false,
        };
    }

    pub fn isPureFoldable(self: IROp) bool {
        return switch (self) {
            .const_int,
            .copy,
            .add,
            .sub,
            .mul,
            .shl,
            .shr,
            .ushr,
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
            => true,
            else => false,
        };
    }
};

/// Single IR instruction — compact layout
pub const IRInst = struct {
    op: IROp,
    dest: u16 = 0, // destination virtual register
    src1: u16 = 0, // first source operand (virtual register)
    src2: u16 = 0, // second source operand
    imm: i64 = 0, // immediate value
    str_idx: u16 = 0, // string table index (for const_str)
    str_len: u16 = 0, // string length (for const_str)
    fn_name_start: u32 = 0, // function name in source
    fn_name_len: u16 = 0,
    fn_source_id: u16 = 0,
    callee_fn_idx: i32 = -1, // resolved IRFn index for O(1) dispatch & method calls
    target_block: u16 = 0, // for jump / cond_jump
    alt_block: u16 = 0, // for cond_jump (false branch)
    args: [8]u16 = @splat(0), // argument virtual registers (up to 8 args, or phi incoming vregs)
    phi_blocks: [8]u16 = @splat(0), // incoming block index for each phi operand
    arg_count: u8 = 0,
    slot: u16 = 0, // stack slot for load_local / store_local / addr_of / alloca
    field_offset: u16 = 0, // for field_access / field_store
    // When false (the default, and what every pass except bounds-hoisting
    // leaves it at) the backends emit the chunk-precise per-access check for
    // bulk reads/writes. The sound span hoist in kor/opt.zig sets it only for
    // accesses it proved lie inside the [start, start+len) range that a
    // `bounds_hoist_guard` on the loop's entry edge verifies at runtime.
    unchecked_access: bool = false,
    // Only meaningful on `call_malloc`. Set by IRGen when the allocation backs
    // a struct literal (`S { ... }`), whose block the language never frees:
    // struct values are immutable aggregates with no destructor and no
    // user-visible `@free`. freeProvenLocalStructs in kor/opt.zig looks for this
    // marker and releases the block right after its last provably non-escaping
    // use, so a struct literal executed inside a loop stops growing RSS. Every
    // other `call_malloc` (user `@malloc`, arrays, tuples, closures) keeps the
    // default false and is left alone: those blocks have an owner the user or
    // another lowering is responsible for.
    struct_alloc: bool = false,
};

pub const MAX_INSTS_PER_BLOCK: u32 = 384;
pub const MAX_BLOCKS_PER_FN: u32 = 192;
pub const MAX_FNS: u32 = 360; // IRModule stays below INT32_MAX bytes (see COMPILER_ARCHITECTURE)
/// Highest vreg index a function may use. Every optimizer table and backend
/// array is sized MAX_VREG_COUNT + 2; the verifier rejects anything above it
/// instead of letting a pass silently skip (and delete) high-numbered defs.
pub const MAX_VREG_COUNT: u32 = 8190;

/// Basic block: a sequence of instructions ending with a terminator
pub const IRBlock = struct {
    label: u16 = 0,
    insts: [MAX_INSTS_PER_BLOCK]IRInst = undefined,
    inst_count: u16 = 0,
};

/// Compile-time accelerator annotations attached to one function by the
/// `@kernel` / `@simd` / `@vnni` / `@wgmma` attribute spellings (and by the
/// equivalent `#[kernel(...)]` family). Zero means "not annotated"; every
/// backend that cannot honor an annotation either ignores it as a documented
/// hint (`@simd` width, `@vnni` attribute on host backends) or rejects the
/// program at compile time (`@wgmma` outside NVPTX, a called `extern` fn on
/// native ELF/Wasm). `is_extern` marks a body-less `extern "C" fn` declaration:
/// the IRFn exists for signature purposes and has zero blocks.
pub const AccelInfo = struct {
    is_extern: bool = false,
    /// bit0 `@fuse`, bit1 `@fuse_opt`: the function is explicitly marked as
    /// a fusion stage, so the inliner treats it as eligible up to the
    /// documented forced-fusion budget.
    fuse: u8 = 0,
    is_kernel: bool = false,
    /// Thread-block cluster width (`@kernel(cluster = N)`), 1..16; 0 with
    /// is_kernel means "no cluster requested".
    kernel_cluster: u32 = 0,
    /// Shared-memory budget in bytes (`@kernel(smem_max = 228KB)`), already
    /// expanded by the parser's KB/MB suffixes and checked against the
    /// 228 KiB/SM Hopper limit there.
    kernel_smem_bytes: u32 = 0,
    /// Requested SIMD lane width (`@simd(N)`), a power of two in 4..64;
    /// 0 = not requested. The native vectorizer uses it as the minimum trip
    /// count for loops it vectorizes in this function.
    simd_width: u32 = 0,
    /// `@vnni` attribute: the function asks for VNNI lowering of the
    /// `@vnni_dot_u8_i8` calls inside it. On x86-64 the dot intrinsic is
    /// dispatched to the AVX-512_VNNI blob whenever the CPU/OS support it
    /// (the attribute itself changes no codegen; it documents intent and is
    /// what `lir ir` reports).
    is_vnni: bool = false,
    /// `@wgmma(...)` attribute: this kernel issues warpgroup MMAs. Rejected
    /// by the parser unless `@kernel` is also present.
    is_wgmma: bool = false,
    /// `@unroll(N)` hint for the counted-loop unroller: 1 keeps loops rolled,
    /// 2..8 requests exactly N repetitions, 0 = optimizer heuristic.
    unroll_factor: u32 = 0,
    /// Declared wgmma tile shape (`@wgmma(m = 64, n = 32, k = 16)`); zeros
    /// mean the intrinsic's fixed m64n32k16 shape.
    wgmma_m: u32 = 0,
    wgmma_n: u32 = 0,
    wgmma_k: u32 = 0,

    pub fn any(self: AccelInfo) bool {
        return self.is_extern or self.is_kernel or self.simd_width != 0 or
            self.is_vnni or self.is_wgmma or self.unroll_factor != 0;
    }
};

/// Raw `parser.TypeTag` ordinals carried on IRFn so the C bridge and the
/// NVPTX emitter can recover declared signatures (IR otherwise erases types
/// to 64-bit vregs). Values must stay in sync with parser.TypeTag.
pub const Tag = struct {
    pub const none: u8 = 0;
    pub const i64_t: u8 = 1;
    pub const bool_: u8 = 2;
    pub const string: u8 = 3;
    pub const void_t: u8 = 4;
    pub const ptr: u8 = 5;
    pub const i8_t: u8 = 7;
    pub const i16_t: u8 = 8;
    pub const i32_t: u8 = 9;
    pub const isize_t: u8 = 10;
    pub const u8_t: u8 = 11;
    pub const u16_t: u8 = 12;
    pub const u32_t: u8 = 13;
    pub const u64_t: u8 = 14;
    pub const usize_t: u8 = 15;
    pub const f32_t: u8 = 19;
    pub const f64_t: u8 = 20;
};

/// IR function
pub const IRFn = struct {
    name_start: u32,
    name_len: u32,
    source_id: u16 = 0,
    owner_struct_plus1: u32 = 0,
    param_slots: [8]u32 = @splat(0),
    param_count: u32 = 0,
    // Bit pi is set when parameter pi has a pointer-like declared type
    // (pointer, string, struct, array, map, chan, fn, tuple, or unknown -
    // the conservative default). fnRetainsArgs in kor/opt.zig only seeds the
    // parameter alias set from pointer-like parameters: storing a scalar
    // parameter into memory can never retain a caller's block. Set from
    // sema's declared parameter types by IRGen; 0xFF (all pointer-like)
    // whenever sema info is unavailable, preserving the old behaviour.
    param_ptr_mask: u8 = 0xFF,
    // Bit pi is set when parameter pi has a STRUCT-VALUE declared type
    // (sema `.struct_t`), as opposed to a raw pointer (`.ptr`, `.ptr_float`,
    // `.ptr_byte`) or a scalar. A struct-value parameter is always a valid,
    // fixed-size, non-null allocation that lives inside one chunk, so the
    // accesses on it can be span-guarded once at the parameter load instead of
    // probed per access (kor/opt.zig elideStructParamChecks, section 18.4).
    // Raw-pointer parameters are nullable and have a runtime length the
    // compiler cannot see, so they are deliberately NOT in this mask and keep
    // their per-access checks. 0 (no struct params) whenever sema info is
    // unavailable - the conservative default that emits no guards.
    param_struct_mask: u8 = 0,
    // Declared parameter/return types as raw parser.TypeTag ordinals (see
    // Tag above), filled by IRGen from the AST param nodes and the fn_decl
    // return tag. Index pi describes param_slots[pi]; Tag.i64_t is the
    // conservative default for synthetic functions (closures, wrappers),
    // whose extra env slot also reads as i64.
    param_tags: [8]u8 = @splat(Tag.i64_t),
    // Pointer element tags parallel to param_tags (parser elem_type of the
    // param node): *u8 -> Tag.u8_t, *f64 -> Tag.f64_t, plain *T -> Tag.none.
    // The C bridge needs them to prototype extern signatures precisely.
    param_elem_tags: [8]u8 = @splat(Tag.none),
    ret_tag: u8 = Tag.i64_t,
    ret_elem_tag: u8 = Tag.none,
    // @kernel/@simd/@vnni/@wgmma annotations and extern-ness, copied from
    // the AST accel table by IRGen.
    accel: AccelInfo = .{},
    blocks: [MAX_BLOCKS_PER_FN]IRBlock = undefined,
    block_count: u16 = 0,
    total_locals: u32 = 0,
    vreg_count: u16 = 1,
    ast_idx: u32 = 0,
    local_addr_taken: [256]bool = @splat(false),
};

pub const StructInfo = struct {
    name_start: u32,
    name_len: u32,
    source_id: u16 = 0,
    field_offsets: [32]u32,
    field_count: u32,
    total_size: u32,
    is_union: bool = false,
};

/// IR module: collection of functions + string table
pub const IRModule = struct {
    fns: [MAX_FNS]IRFn = undefined,
    fn_count: u32 = 0,
    // String table
    strings: [16384]u8 = undefined,
    string_len: u32 = 0,
    string_offsets: [512]u32 = undefined,
    string_lens: [512]u32 = undefined,
    string_hashes: [512]u64 = undefined,
    string_hash_slots: [1024]u16 = @splat(0),
    string_count: u32 = 0,
    string_overflowed: bool = false,
    // Struct definitions (carried through from AST)
    struct_defs: [256]StructInfo = undefined,
    struct_count: u32 = 0,
    // Source references + owned synthetic text buffer (source_id == 63)
    sources: [64][]const u8 = undefined,
    source_count: u32 = 0,
    synth_buf: [65536]u8 = undefined,
    synth_len: u32 = 0,

    pub fn init(self: *IRModule) void {
        self.fn_count = 0;
        self.string_len = 0;
        self.string_count = 0;
        @memset(&self.string_hash_slots, 0);
        self.string_overflowed = false;
        self.struct_count = 0;
        self.source_count = 0;
        self.synth_len = 0;
    }

    pub fn initFnSlot(f: *IRFn, name_start: u32, name_len: u32, source_id: u16, ast_idx: u32, owner_struct_plus1: u32) void {
        f.name_start = name_start;
        f.name_len = name_len;
        f.source_id = source_id;
        f.owner_struct_plus1 = owner_struct_plus1;
        @memset(&f.param_slots, 0);
        f.param_count = 0;
        f.param_ptr_mask = 0xFF;
        f.param_struct_mask = 0;
        @memset(&f.param_tags, Tag.i64_t);
        @memset(&f.param_elem_tags, Tag.none);
        f.ret_tag = Tag.i64_t;
        f.ret_elem_tag = Tag.none;
        f.accel = .{};
        f.block_count = 0;
        f.total_locals = 0;
        f.vreg_count = 1;
        f.ast_idx = ast_idx;
        @memset(&f.local_addr_taken, false);
    }

    pub fn addSynthName(self: *IRModule, name: []const u8) struct { start: u32, len: u32 } {
        const start = self.synth_len;
        const avail = self.synth_buf.len - @as(usize, start);
        const len: u32 = @intCast(@min(name.len, avail));
        if (len > 0) {
            @memcpy(self.synth_buf[start..][0..len], name[0..len]);
            self.synth_len += len;
        }
        return .{ .start = start, .len = len };
    }

    pub fn addString(self: *IRModule, str: []const u8) u32 {
        if (self.string_overflowed) return 0;
        if (self.string_count > self.string_offsets.len or
            self.string_len > self.strings.len)
        {
            self.string_overflowed = true;
            return 0;
        }

        const hash = stringHash(str);
        const mask: usize = self.string_hash_slots.len - 1;
        var bucket: usize = @intCast(hash & mask);
        while (true) {
            const entry = self.string_hash_slots[bucket];
            if (entry == 0) break;
            const idx: usize = @as(usize, entry) - 1;
            if (idx >= self.string_count) {
                self.string_overflowed = true;
                return 0;
            }
            const off: usize = self.string_offsets[idx];
            const len: usize = self.string_lens[idx];
            if (self.string_hashes[idx] == hash and off <= self.string_len and
                len <= self.string_len - off and len == str.len and
                eql(self.strings[off..][0..len], str))
            {
                return @intCast(idx);
            }
            bucket = (bucket + 1) & mask;
        }

        const needed = std.math.add(usize, str.len, 1) catch {
            self.string_overflowed = true;
            return 0;
        };
        const used: usize = self.string_len;
        if (@as(usize, self.string_count) >= self.string_offsets.len or
            used > self.strings.len or needed > self.strings.len - used)
        {
            self.string_overflowed = true;
            return 0;
        }

        const idx = self.string_count;
        const off = self.string_len;
        @memcpy(self.strings[used..][0..str.len], str);
        self.strings[used + str.len] = 0;
        self.string_len += @intCast(needed);
        self.string_offsets[idx] = off;
        self.string_lens[idx] = @intCast(str.len);
        self.string_hashes[idx] = hash;

        bucket = @intCast(hash & mask);
        while (self.string_hash_slots[bucket] != 0) : (bucket = (bucket + 1) & mask) {}
        self.string_hash_slots[bucket] = @intCast(idx + 1);
        self.string_count += 1;
        return idx;
    }

    pub fn sourceFor(self: *const IRModule, source_id: u16, fallback: []const u8) []const u8 {
        if (source_id == 63) return self.synth_buf[0..self.synth_len];
        if (source_id < self.source_count) return self.sources[source_id];
        return fallback;
    }

    pub fn formatModule(self: *const IRModule, source: []const u8, writer: anytype) !void {
        var fi: u32 = 0;
        while (fi < self.fn_count) : (fi += 1) {
            const f = &self.fns[fi];
            const fsrc = self.sourceFor(f.source_id, source);
            const fn_name = if (@as(usize, f.name_start) + @as(usize, f.name_len) <= fsrc.len)
                fsrc[f.name_start..][0..f.name_len]
            else
                "<fn>";
            try writer.print("FN {s} (params={d}, locals={d}, blocks={d}", .{
                fn_name,
                f.param_count,
                f.total_locals,
                f.block_count,
            });
            if (f.accel.any()) {
                try writer.print(" accel:{s}{s}{s}{s}", .{
                    if (f.accel.is_extern) " extern" else "",
                    if (f.accel.is_kernel) " kernel" else "",
                    if (f.accel.is_vnni) " vnni" else "",
                    if (f.accel.is_wgmma) " wgmma" else "",
                });
                if (f.accel.kernel_cluster != 0) try writer.print(" cluster={d}", .{f.accel.kernel_cluster});
                if (f.accel.kernel_smem_bytes != 0) try writer.print(" smem={d}", .{f.accel.kernel_smem_bytes});
                if (f.accel.simd_width != 0) try writer.print(" simd={d}", .{f.accel.simd_width});
                if (f.accel.wgmma_m != 0 or f.accel.wgmma_n != 0 or f.accel.wgmma_k != 0)
                    try writer.print(" wgmma_shape={d}x{d}x{d}", .{ f.accel.wgmma_m, f.accel.wgmma_n, f.accel.wgmma_k });
                if (f.accel.unroll_factor != 0) try writer.print(" unroll={d}", .{f.accel.unroll_factor});
            }
            try writer.print("):\n", .{});
            var bi: u16 = 0;
            while (bi < f.block_count) : (bi += 1) {
                const b = &f.blocks[bi];
                try writer.print("  B{d}:\n", .{bi});
                var ii: u16 = 0;
                while (ii < b.inst_count) : (ii += 1) {
                    const inst = b.insts[ii];
                    try writer.print("    [{d}] ", .{ii});
                    try formatInst(inst, self, source, writer);
                }
            }
        }
    }

    pub fn dumpModule(self: *const IRModule, source: []const u8) void {
        var buf: [256 << 10]u8 = undefined;
        var fbs = std.Io.Writer.fixed(&buf);
        self.formatModule(source, &fbs) catch |err| {
            std.debug.print("\n[ir dump truncated: {s}]\n", .{@errorName(err)});
        };
        util.printStr(fbs.buffered());
    }
};

fn formatInst(inst: IRInst, module: *const IRModule, source: []const u8, writer: anytype) !void {
    switch (inst.op) {
        .const_int => try writer.print("v{d} = const {d}\n", .{ inst.dest, inst.imm }),
        .const_str => try writer.print("v{d} = const_str #{d} (len={d})\n", .{ inst.dest, inst.str_idx, inst.str_len }),
        .copy => try writer.print("v{d} = copy v{d}\n", .{ inst.dest, inst.src1 }),
        .phi => {
            try writer.print("v{d} = phi(", .{inst.dest});
            for (0..inst.arg_count) |pi| {
                if (pi > 0) try writer.print(", ", .{});
                try writer.print("B{d}: v{d}", .{ inst.phi_blocks[pi], inst.args[pi] });
            }
            try writer.print(")\n", .{});
        },
        .load_local => try writer.print("v{d} = load local[{d}]\n", .{ inst.dest, inst.slot }),
        .store_local => try writer.print("store v{d} -> local[{d}]\n", .{ inst.src1, inst.slot }),
        .alloca => try writer.print("v{d} = alloca local[{d}] ({d}B)\n", .{ inst.dest, inst.slot, inst.imm }),
        .addr_of => try writer.print("v{d} = addr_of local[{d}]\n", .{ inst.dest, inst.slot }),
        .deref_load => try writer.print("v{d} = *v{d}\n", .{ inst.dest, inst.src1 }),
        .deref_store => try writer.print("*v{d} = v{d}\n", .{ inst.src1, inst.src2 }),
        .field_access => try writer.print("v{d} = *(v{d} + {d})\n", .{ inst.dest, inst.src1, inst.field_offset }),
        .field_store => try writer.print("*(v{d} + {d}) = v{d}\n", .{ inst.src1, inst.field_offset, inst.src2 }),
        .add, .sub, .mul, .div, .udiv, .mod, .umod, .shl, .shr, .ushr, .bit_and, .bit_or, .bit_xor, .fadd, .fsub, .fmul, .fdiv => try writer.print("v{d} = {s} v{d}, v{d}\n", .{ inst.dest, @tagName(inst.op), inst.src1, inst.src2 }),
        .fmadd => try writer.print("v{d} = fmadd v{d}, v{d}, v{d}\n", .{ inst.dest, inst.src1, inst.src2, inst.imm }),
        .cmp_eq, .cmp_ne, .cmp_lt, .cmp_le, .cmp_gt, .cmp_ge, .ucmp_lt, .ucmp_le, .ucmp_gt, .ucmp_ge, .fcmp_eq, .fcmp_ne, .fcmp_lt, .fcmp_le, .fcmp_gt, .fcmp_ge => try writer.print("v{d} = {s} v{d}, v{d}\n", .{ inst.dest, @tagName(inst.op), inst.src1, inst.src2 }),
        .f64_to_bits, .f64_from_bits => try writer.print("v{d} = {s} v{d}\n", .{ inst.dest, @tagName(inst.op), inst.args[0] }),
        .gemm_f64 => try writer.print("v{d} = gemm_f64 a=v{d} b=v{d} c=v{d} m=v{d} k=v{d} n=v{d} flags=v{d}\n", .{ inst.dest, inst.args[0], inst.args[1], inst.args[2], inst.args[3], inst.args[4], inst.args[5], inst.args[6] }),
        .call_vnni_dot => try writer.print("v{d} = vnni_dot_u8_i8 x=v{d} w=v{d} n=v{d}\n", .{ inst.dest, inst.args[0], inst.args[1], inst.args[2] }),
        .call_wgmma_mma => try writer.print("v{d} = wgmma_m64n32k16 desc_a=v{d} desc_b=v{d} acc=v{d} scale_d=v{d}\n", .{ inst.dest, inst.args[0], inst.args[1], inst.args[2], inst.args[3] }),
        .ce_head_f64 => try writer.print("v{d} = ce_head_f64 h2=v{d} head=v{d} targets=v{d} dhead=v{d} dh2=v{d} n_pos=v{d} meta=v{d}\n", .{ inst.dest, inst.args[0], inst.args[1], inst.args[2], inst.args[3], inst.args[4], inst.args[5], inst.args[6] }),
        .swiglu_fwd_f64 => try writer.print("v{d} = swiglu_fwd_f64 g=v{d} u=v{d} out=v{d} n=v{d}\n", .{ inst.dest, inst.args[0], inst.args[1], inst.args[2], inst.args[3] }),
        .swiglu_bwd_f64 => try writer.print("v{d} = swiglu_bwd_f64 da=v{d} g=v{d} u=v{d} dg=v{d} du=v{d} n=v{d}\n", .{ inst.dest, inst.args[0], inst.args[1], inst.args[2], inst.args[3], inst.args[4], inst.args[5] }),
        .dwconv1d_fwd_f64 => try writer.print("v{d} = dwconv1d_fwd_f64 x=v{d} w=v{d} out=v{d} t_len=v{d} d=v{d} win=v{d}\n", .{ inst.dest, inst.args[0], inst.args[1], inst.args[2], inst.args[3], inst.args[4], inst.args[5] }),
        .dwconv1d_bwd_f64 => try writer.print("v{d} = dwconv1d_bwd_f64 x=v{d} w=v{d} dout=v{d} dx=v{d} dw=v{d} t_len=v{d} packed=v{d}\n", .{ inst.dest, inst.args[0], inst.args[1], inst.args[2], inst.args[3], inst.args[4], inst.args[5], inst.args[6] }),
        .win_attn_fwd_f64 => try writer.print("v{d} = win_attn_fwd_f64 q=v{d} k=v{d} v=v{d} out=v{d} t_len=v{d} dims=v{d}\n", .{ inst.dest, inst.args[0], inst.args[1], inst.args[2], inst.args[3], inst.args[4], inst.args[5] }),
        .win_attn_bwd_f64 => try writer.print("v{d} = win_attn_bwd_f64 ptrs=v{d} t_len=v{d} dims=v{d}\n", .{ inst.dest, inst.args[0], inst.args[1], inst.args[2] }),
        .neg, .fneg, .itof, .uitof, .ftoi, .ftou, .f32_to_f64, .f64_to_f32, .bit_not, .logic_not, .sext8, .sext16, .sext32, .zext8, .zext16, .zext32 => try writer.print("v{d} = {s} v{d}\n", .{ inst.dest, @tagName(inst.op), inst.src1 }),
        .select => try writer.print("v{d} = select v{d} ? v{d} : v{d}\n", .{ inst.dest, inst.src1, inst.src2, if (inst.arg_count > 0) inst.args[0] else 0 }),
        .fn_addr => try writer.print("v{d} = fn_addr #{d}\n", .{ inst.dest, inst.callee_fn_idx }),
        .call_indirect => try writer.print("v{d} = call_indirect v{d}({d} args)\n", .{ inst.dest, inst.src1, inst.arg_count }),
        .jump => try writer.print("jump B{d}\n", .{inst.target_block}),
        .cond_jump => try writer.print("cond_jump v{d} ? B{d} : B{d}\n", .{ inst.src1, inst.target_block, inst.alt_block }),
        .ret => try writer.print("ret v{d}\n", .{inst.src1}),
        .unreachable_trap => try writer.print("unreachable\n", .{}),
        .call => {
            const csrc = module.sourceFor(inst.fn_source_id, source);
            const cname = if (@as(usize, inst.fn_name_start) + @as(usize, inst.fn_name_len) <= csrc.len)
                csrc[inst.fn_name_start..][0..inst.fn_name_len]
            else
                "<call>";
            try writer.print("v{d} = call {s}({d} args)\n", .{ inst.dest, cname, inst.arg_count });
        },
        else => try writer.print("v{d} = {s} (args={d})\n", .{ inst.dest, @tagName(inst.op), inst.arg_count }),
    }
}
