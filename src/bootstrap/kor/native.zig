// ════════════════════════════════════════════════════════════════════════════
// IR CODEGEN — Linear-scan regalloc + coalescing + immediate folding +
//              x86-64 machine code + slab allocator + ELF64 emitter
// ════════════════════════════════════════════════════════════════════════════

const std = @import("std");

/// Hot-loop alignment modulus, in bytes.
///
/// Loop headers are padded so their first instruction starts on a
/// ALIGN_LOOP_MOD boundary. The front end fetches/decodes 16-byte windows and
/// groups instructions into 32-byte regions, so a loop header that straddles a
/// region boundary re-decodes on every iteration; the penalty is paid once per
/// iteration and is invisible in instruction counts.
///
/// Measured on the NOEMA v3 trainer (ai/noema_v3/perf/loop_alignment.md):
/// q6_compute_cost_ms 4467 -> 4177 (-6.5%), faster in 8/9 paired rounds, with
/// bit-identical training output. 16 was measurably worse than 32 here, 64 was
/// worse than both, and aligning function entries as well regressed q6 by 9.7%.
const ALIGN_LOOP_MOD: u32 = 32;

const builtin = @import("builtin");

/// Sampled once per compile, from the machine the compiler is running on.
///
/// LIR's native backend already emits code for exactly this machine: a static
/// ELF with no interpreter, no libc, no dynamic relocations and hand-written
/// syscalls. Nothing about the artifact is portable to another ABI, so learning
/// which instructions the host decodes is not a new assumption -- it is the
/// assumption the backend already makes. What changes is that an instruction
/// the host lacks must never reach the artifact, because a #UD on someone
/// else's older CPU is a silent crash. That is why every feature consumed here
/// is paired with a fail-closed guard in emitStartStub.
fn hostHasPopcnt() bool {
    if (builtin.target.cpu.arch != .x86_64) return false;
    var eax: u32 = undefined;
    var ebx: u32 = undefined;
    var ecx: u32 = undefined;
    var edx: u32 = undefined;
    // CPUID leaf 1, subleaf 0. Zig 0.17 supports multiple register outputs,
    // so each CPUID result has its own constraint (no pointer dance).
    asm volatile ("cpuid"
        : [a] "={eax}" (eax),
          [b] "={ebx}" (ebx),
          [c] "={ecx}" (ecx),
          [d] "={edx}" (edx),
        : [leaf] "{eax}" (@as(u32, 1)),
          [sub] "{ecx}" (@as(u32, 0)),
    );
    const leaf1 = [4]u32{ eax, ebx, ecx, edx };
    return (leaf1[2] >> 23) & 1 == 1; // CPUID.1:ECX.POPCNT[bit 23]
}
const util = @import("../util.zig");
const ir_mod = @import("ir.zig");
const sha256_blob = @import("../sha256_blob.zig");
const gemm_blob = @import("../gemm_blob.zig");
const ce_head_blob = @import("../ce_head_blob.zig");
const swiglu_blob = @import("../swiglu_blob.zig");
const dwconv1d_blob = @import("../dwconv1d_blob.zig");
const win_attn_blob = @import("../win_attn_blob.zig");
const vnni_blob = @import("../vnni_blob.zig");

const IRModule = ir_mod.IRModule;
const IRFn = ir_mod.IRFn;
const IRBlock = ir_mod.IRBlock;
const IRInst = ir_mod.IRInst;
const IROp = ir_mod.IROp;

const eql = util.eql;
const write16 = util.write16;
const write32 = util.write32;
const write64 = util.write64;

fn stringHash(bytes: []const u8) u64 {
    var hash: u64 = 14695981039346656037;
    for (bytes) |byte| hash = (hash ^ byte) *% 1099511628211;
    return hash;
}

// x86-64 GPR indices:
// 0=rax, 1=rcx, 2=rdx, 3=rbx, 4=rsp, 5=rbp, 6=rsi, 7=rdi, 8..15=r8..r15
// Reserved scratch: rax(0), rcx(1), rdx(2), rsp(4), rbp(5), r11(11)
const ARG_REGS = [_]u8{ 7, 6, 2, 1, 8, 9 }; // rdi, rsi, rdx, rcx, r8, r9
const CALLER_SAVED_POOL = [_]u8{ 8, 9, 10, 6, 7 }; // r8, r9, r10, rsi, rdi (r11 reserved scratch!)
const CALLEE_SAVED_POOL = [_]u8{ 3, 12, 13, 14, 15 }; // rbx, r12, r13, r14, r15
const ALL_ALLOC_REGS = [_]u8{ 8, 9, 10, 6, 7, 3, 12, 13, 14, 15 };
const NO_REG: u8 = 0xFF;

/// No SSE register currently holds this vreg's f64 value.
const NO_XMM: u8 = 0xFF;
/// SSE registers owned by the f64 register cache. xmm0..xmm3 are the emitter's
/// own scratch: every SSE sequence it already emits (the f64 arithmetic below,
/// the sqrt/round/floor builtins) works in those four, and so do the runtime
/// routines at the end of this file. xmm4..xmm15 are untouched by all of that,
/// which is also what lets a bounds-check trap call run without disturbing a
/// cached value: the trap routines stay inside xmm0..xmm3.
const FP_XMM_FIRST: u8 = 4;
const FP_XMM_LAST: u8 = 15;
const FP_XMM_COUNT: usize = FP_XMM_LAST - FP_XMM_FIRST + 1;
/// How many literal factors one loop may keep in SSE registers across its back
/// edge. Four is what the inner loops of the training kernels use, and it leaves
/// eight of the twelve cache registers to the round-robin.
const FP_PIN_MAX: usize = 4;
/// How many blocks outside a pinned loop may jump into its header. Each one is a
/// place the loads have to be emitted, and a loop with more entries than this is
/// left alone rather than given a longer tail of loads.
const FP_PIN_MAX_PREDS: usize = 8;
/// How many phi webs one loop may keep in SSE registers of their own, how many
/// vregs one web may have, and how far the merge that builds them is willing to
/// look. A web is the set of f64 vregs that the copies lowering one loop-carried
/// variable tie together - the header phi, a value per arm and the latch copy -
/// and they hold the same number at different points of one iteration, so they
/// share one register.
const FP_WEB_MAX: usize = 3;
const FP_WEB_MAX_MEMBERS: usize = 8;
const FP_WEB_CAND_MAX: usize = 8;
const FP_WEB_MAX_EDGES: usize = 32;
/// Pins and webs together. Twelve cache registers minus this is what the
/// round-robin still has for a loop's intermediates, and four is the least that
/// leaves a chain of the usual length unevicted.
const FP_RESERVE_MAX: usize = 8;
/// "This vreg belongs to no phi web", the u8 counterpart of NO_XMM.
const NO_WEB: u8 = 0xFF;

const EXP_SUM_CONSTANTS = [_]u64{
    @bitCast(@as(f64, 0.693147180559945309417232121458176568)),
    @bitCast(@as(f64, -80.0)),
    @bitCast(@as(f64, 80.0)),
    @bitCast(@as(f64, 1.0 / 87178291200.0)),
    @bitCast(@as(f64, 1.0 / 6227020800.0)),
    @bitCast(@as(f64, 1.0 / 479001600.0)),
    @bitCast(@as(f64, 1.0 / 39916800.0)),
    @bitCast(@as(f64, 1.0 / 3628800.0)),
    @bitCast(@as(f64, 1.0 / 362880.0)),
    @bitCast(@as(f64, 1.0 / 40320.0)),
    @bitCast(@as(f64, 1.0 / 5040.0)),
    @bitCast(@as(f64, 1.0 / 720.0)),
    @bitCast(@as(f64, 1.0 / 120.0)),
    @bitCast(@as(f64, 1.0 / 24.0)),
    @bitCast(@as(f64, 1.0 / 6.0)),
    @bitCast(@as(f64, 0.5)),
    1023,
    @bitCast(@as(f64, 1.0)),
    @bitCast(@as(f64, 5.54062238439351e34)),
};

const MAX_CODE_BYTES = 2097152;
const MAX_RODATA_BYTES = 262144;
pub const MAX_VREGS = ir_mod.MAX_VREG_COUNT + 2; // exported for the backend's pre-codegen capacity gate
const DATA_VADDR: u64 = 0x1000000; // 64 KiB RW zero-init page: [0x00]=argc, [0x08]=argv, [0x10..0x67]=slab, [0x68]=envp, [0x70]=heap_secret, [0x78]=stack_canary, [0x80]=slab_cur_base, [0x88]=heap_min, [0x90]=heap_max, [0x98]=region_count, [0xA0]=is_multithreaded, [0xB0]=free_ring_cursor, [0xB8]=AVX2 usable, [0xB9]=FMA usable, [0xBA]=AVX512F usable, [0x100..]=region_dir
const REGION_DIR_CAP: u32 = 4080;

const FnInfo = struct {
    name_start: u32,
    name_len: u32,
    source_id: u16,
    ir_fn_idx: u32,
    param_count: u32,
    code_offset: u32,
    param_store_offset: u32,
};

const RelocKind = enum(u8) {
    jmp32, // E9 disp32 (5B -> 2B EB disp8)
    jcc32, // 0F 8x disp32 (6B -> 2B 7x disp8)
    call32, // E8 disp32 (5B)
    rip_code, // 48/4C 8D reg, [rip + disp32] (7B)
    rip_rodata, // 48/4C 8D reg, [rip + disp32] (7B)
};

const TargetKind = enum(u8) {
    code_offset,
    block,
    fn_call,
    fn_tail,
    printint,
    malloc_fn,
    free_fn,
    chk_heap1_fn,
    chk_heap4_fn,
    chk_heap8_fn,
    chk_ptr_n_fn,
    chk_cfi_fn,
    add_region_fn,
    register_region_fn,
    unregister_region_fn,
    gemm_f64_fn,
    vnni_dot_fn,
    ce_head_f64_fn,
    swiglu_fwd_fn,
    swiglu_bwd_fn,
    dwconv1d_fwd_fn,
    dwconv1d_bwd_fn,
    win_attn_fwd_fn,
    win_attn_bwd_fn,
    split_fn,
    array_new_fn,
    array_push_fn,
    array_get_fn,
    array_set_fn,
    float_to_str_fn,
    str_to_float_fn,
    sin_fn,
    cos_fn,
    sha256_fn,
    map_new_fn,
    map_set_fn,
    map_get_fn,
    map_has_fn,
    map_del_fn,
    chan_new_fn,
    chan_send_fn,
    chan_recv_fn,
    assert_fail_fn,
    text_start,
    text_end,
    rodata,
};

const SignedDivMagic = struct { multiplier: i64, shift: u8 };

// Hacker's Delight signed division by an invariant positive divisor. The
// generated quotient is corrected toward zero, matching LIR's idiv semantics.
fn signedDivMagic(divisor: i64) SignedDivMagic {
    const d: u128 = @intCast(divisor);
    const two63: u128 = @as(u128, 1) << 63;
    const anc = two63 - 1 - (two63 % d);
    var p: u32 = 63;
    var q1 = two63 / anc;
    var r1 = two63 - q1 * anc;
    var q2 = two63 / d;
    var r2 = two63 - q2 * d;
    while (true) {
        p += 1;
        q1 *= 2;
        r1 *= 2;
        if (r1 >= anc) {
            q1 += 1;
            r1 -= anc;
        }
        q2 *= 2;
        r2 *= 2;
        if (r2 >= d) {
            q2 += 1;
            r2 -= d;
        }
        const delta = d - r2;
        if (!(q1 < delta or (q1 == delta and r1 == 0))) break;
    }
    const multiplier: i64 = @bitCast(@as(u64, @truncate(q2 + 1)));
    return .{ .multiplier = multiplier, .shift = @intCast(p - 64) };
}

const DeferredDiv64 = struct {
    j_div64: u32,
    resume_pos: u32,
    res_reg: u8,
    dest: u16,
    known_c: bool,
    known_imm: i64,
};

// Out-of-line cold body for the hottest pointer checks.
//
// The inline form emits hot path + cold half next to each other; the cold half
// (NULL/kernel-range/heap-range screening and the `call` into the verifier) is
// never executed by a correct program but occupies the same I-cache lines as
// the loop around the access. Measured on 03_sieve with the cold half deleted
// entirely (unsound build, just for headroom): 59.0 ms -> 43.8 ms, i.e. 1.35x
// of the workload is spent *fetching* code that never runs.
//
// The deferred form keeps the hot path and parks the cold half after the
// function's last block. Both the branches out of the hot path and the jump
// back are real relocs - `relaxAndPatch` shortens jumps, so hand-written disp8
// bytes would go stale.
// Out-of-line cold body for a fixed-array bounds check. The hot path is one
// not-taken `jae`; the trap is a `ud2` parked after the function's code, which
// is the difference between a guard that costs ~0.4 % of a training step and
// one that costs 15 % (`jb .ok` is taken on every in-bounds iteration).
const DeferredBoundsTrap = struct {
    j_trap: u32,
};

const DeferredPtrCold = struct {
    j_cold1: u32, // jb cold (pointer < cached chunk start)
    j_cold2: u32, // ja cold (pointer > cached chunk end - 8)
    reg: u8, // register still holding the pointer at the access site
    access_bytes: u8,
    resume_pos: u32, // code offset the cold body jumps back to
};

const Reloc = struct {
    kind: RelocKind,
    opcode_pos: u32,
    instr_len: u8,
    cc: u8 = 0,
    target_kind: TargetKind,
    target_id: u32,
    fn_idx: u32 = 0,
    relaxed: bool = false,
};

pub const IRCodegen = struct {
    code: [MAX_CODE_BYTES]u8 = undefined,
    code_len: u32 = 0,
    overflowed: bool = false,
    invalid_reference: bool = false,

    rodata: [MAX_RODATA_BYTES]u8 = undefined,
    rodata_len: u32 = 0,
    string_offsets: [2048]u32 = undefined,
    string_lens: [2048]u32 = undefined,
    string_hashes: [2048]u64 = undefined,
    string_hash_slots: [4096]u16 = @splat(0),
    string_count: u32 = 0,

    src: []const u8 = "",
    ir: *const IRModule = undefined,

    // Functions & blocks
    fns: [ir_mod.MAX_FNS]FnInfo = undefined,
    fn_count: u32 = 0,
    block_offsets: [ir_mod.MAX_FNS][ir_mod.MAX_BLOCKS_PER_FN]u32 = undefined,
    printint_offset: u32 = 0,
    malloc_offset: u32 = 0,
    free_offset: u32 = 0,
    chk_heap1_offset: u32 = 0,
    chk_heap4_offset: u32 = 0,
    chk_heap8_offset: u32 = 0,
    chk_ptr_n_offset: u32 = 0,
    gemm_f64_offset: u32 = 0,
    uses_gemm_f64: bool = false,
    vnni_dot_offset: u32 = 0,
    uses_vnni_dot: bool = false,
    ce_head_f64_offset: u32 = 0,
    uses_ce_head_f64: bool = false,
    swiglu_fwd_offset: u32 = 0,
    uses_swiglu_fwd: bool = false,
    swiglu_bwd_offset: u32 = 0,
    uses_swiglu_bwd: bool = false,
    dwconv1d_fwd_offset: u32 = 0,
    uses_dwconv1d_fwd: bool = false,
    dwconv1d_bwd_offset: u32 = 0,
    uses_dwconv1d_bwd: bool = false,
    win_attn_fwd_offset: u32 = 0,
    uses_win_attn_fwd: bool = false,
    win_attn_bwd_offset: u32 = 0,
    uses_win_attn_bwd: bool = false,
    chk_cfi_offset: u32 = 0,
    cfi_table_rodata_off: u32 = 0,
    cfi_targets: [ir_mod.MAX_FNS]u32 = @splat(0),
    cfi_target_count: u32 = 0,
    add_region_offset: u32 = 0,
    register_region_offset: u32 = 0,
    unregister_region_offset: u32 = 0,
    split_offset: u32 = 0,
    array_new_offset: u32 = 0,
    array_push_offset: u32 = 0,
    array_get_offset: u32 = 0,
    array_set_offset: u32 = 0,
    float_to_str_offset: u32 = 0,
    str_to_float_offset: u32 = 0,
    sin_offset: u32 = 0,
    cos_offset: u32 = 0,
    // Offset of the copied SHA-256 machine-code blob in the runtime section,
    // and the rodata offset of its 64-entry round-constant table K.
    sha256_offset: u32 = 0,
    sha256_k_rodata_off: u32 = 0,
    exp_sum_consts_rodata_off: u32 = 0,
    uses_exp_sum: bool = false,
    map_new_offset: u32 = 0,
    map_set_offset: u32 = 0,
    map_get_offset: u32 = 0,
    map_has_offset: u32 = 0,
    map_del_offset: u32 = 0,
    chan_new_offset: u32 = 0,
    chan_send_offset: u32 = 0,
    chan_recv_offset: u32 = 0,
    assert_fail_offset: u32 = 0,
    text_user_start: u32 = 0,
    text_user_end: u32 = 0,

    // Relocations
    relocs: [131072]Reloc = undefined,
    reloc_count: u32 = 0,

    // Current function allocation & frame state
    cur_fn_idx: u32 = 0,
    cur_total_locals: u32 = 0,
    cur_num_spills: u32 = 0,
    cur_callee_regs: [5]u8 = undefined,
    cur_callee_count: u32 = 0,
    cur_frame_active: bool = true,
    cur_canary_active: bool = false,
    cur_stack_adj: u32 = 0,
    cur_next_emit_bi: u16 = 0xFFFF,

    // Per-vreg allocation state (for current function)
    vreg_reg: [MAX_VREGS]u8 = undefined,
    vreg_spill_slot: [MAX_VREGS]u32 = undefined,
    // ── addressing-mode fold state (see planAddrFolds) ──────────────────
    // Keyed by the address vreg consumed by a memory access: either the result
    // of `call_ptr_add` for a builtin access or `.add` for a dereference.
    // `vreg_fold_base[v] == 0` means v is not folded and the ordinary path runs.
    vreg_fold_base: [MAX_VREGS]u16 = @splat(0),
    vreg_fold_idx: [MAX_VREGS]u16 = @splat(0),
    vreg_fold_scale: [MAX_VREGS]u8 = @splat(0),
    vreg_fold_disp: [MAX_VREGS]i32 = @splat(0),
    /// Set when the folded access is a byte access rather than a 64-bit one, so
    /// the emitter picks `movzbl`/`movb` instead of `mov`. Decided together with
    /// the rest of the fold in planAddrFolds and read only by
    /// emitFoldedMemAccess; the two can never disagree about the width because
    /// there is one table.
    vreg_fold_byte: [MAX_VREGS]bool = @splat(false),
    /// A vreg whose defining instruction is folded into a memory operand and
    /// therefore must not be emitted at all.
    vreg_fold_away: [MAX_VREGS]bool = @splat(false),
    /// Registers this function's allocator handed to a vreg. Scratch picks
    /// stay away from them, which the unfolded paths cannot promise.
    reg_is_allocated: [16]bool = @splat(false),
    vreg_def_cnt: [MAX_VREGS]u16 = undefined,
    vreg_last_use: [MAX_VREGS]u32 = undefined,
    vreg_start: [MAX_VREGS]u32 = undefined,
    vreg_end: [MAX_VREGS]u32 = undefined,
    vreg_crosses_call: [MAX_VREGS]bool = undefined,
    vreg_const_known: [MAX_VREGS]bool = undefined,
    vreg_const_imm: [MAX_VREGS]i64 = undefined,
    vreg_elided_const: [MAX_VREGS]bool = undefined,
    /// Wide (non-imm32) constants that are declared once and reused: they keep a
    /// hardware register instead of being re-materialised with `movabs` at
    /// every use.
    vreg_keep_const_reg: [MAX_VREGS]bool = undefined,
    /// For a wide constant that duplicates an already-kept one: the vreg whose
    /// register holds the same bits. 0 means "not a duplicate".
    vreg_keep_const_dup: [MAX_VREGS]u16 = undefined,
    vreg_copy_hint: [MAX_VREGS]u16 = undefined,
    /// Set when `r = select (x > neg x) ? x : neg x` was recognised as |x| and
    /// `r` was folded onto `x`'s register. The emitter reads this as the
    /// authority on whether to fuse: the allocator has already merged the two
    /// live ranges, so emitting the three instructions one at a time would
    /// write the result over a value the generic `.select` path still reads.
    vreg_abs_alias: [MAX_VREGS]u16 = undefined,
    vreg_pref_hw_reg: [MAX_VREGS]u8 = undefined,
    /// Marks a `.shr` that starts the native `x ^ (x >> 32) ^ next` fusion.
    /// The allocator aliases the final XOR result to x; emission replaces the
    /// four-instruction IR chain with the reordered in-place sequence.
    vreg_fused_xor_start: [MAX_VREGS]bool = undefined,
    /// For each fused result, the product register it can reuse.
    vreg_fused_xor_product: [MAX_VREGS]u16 = undefined,
    /// Magic multipliers of constant divisors used inside a loop, parked in a
    /// callee-saved register for the whole function (one `movabs` at entry
    /// instead of one per division).
    cur_magic_vals: [4]i64 = .{ 0, 0, 0, 0 },
    cur_magic_shifts: [4]u8 = .{ 0, 0, 0, 0 },
    cur_magic_regs: [4]u8 = .{ NO_REG, NO_REG, NO_REG, NO_REG },
    cur_magic_count: usize = 0,
    cur_extra_callee: [4]u8 = .{ NO_REG, NO_REG, NO_REG, NO_REG },
    cur_extra_callee_count: usize = 0,
    cur_keep_const_vregs: [MAX_VREGS]u16 = undefined,
    pending_keep_const_vregs: [MAX_VREGS]u16 = undefined,
    pending_keep_const_count: usize = 0,
    cur_keep_const_count: usize = 0,
    /// ── f64 SSE register cache ────────────────────────────────────────
    /// The floating-point ops below hold f64 values as bit patterns in GPR
    /// vregs, so each add/mul costs two `movq` to get its operands into xmm and
    /// one more to put the result back: three moves per arithmetic instruction.
    /// A numeric loop spends most of its body on them.
    ///
    /// This cache keeps f64 values in xmm4..xmm15 instead. Three rules make it
    /// sound, and the invariant they maintain is: *a cached vreg's GPR home
    /// holds its current value whenever the cache does not.*
    ///
    ///   * Only a vreg whose every definition is an op this cache implements is
    ///     ever given an SSE register, plus wide f64 constants, which are
    ///     immutable and have no home to go stale.
    ///   * A cached vreg that anything outside the cache can read or write is
    ///     "escaped": every store also writes the GPR home through, so whoever
    ///     reads it finds the right value. Only a provably private value is
    ///     left in xmm alone.
    ///   * Every xmm register is caller-saved, so the cache is emptied before
    ///     any op that can clobber it. A vreg live across such an op is escaped
    ///     by the allocator's own `vreg_crosses_call` analysis, so its home is
    ///     current and emptying the cache costs no code at all.
    ///
    /// An evicted value with no current home is written back first, which is
    /// what keeps the invariant true across evictions.
    fp_xmm: [MAX_VREGS]u8 = undefined,
    /// vreg currently held in each SSE register, 0 when the register is free.
    fp_xmm_owner: [16]u16 = undefined,
    /// Round-robin hand for choosing an eviction victim, so a loop cycling
    /// through more values than there are registers does not always punish the
    /// same one.
    fp_xmm_clock: u8 = FP_XMM_FIRST,
    /// vreg holds an f64 value produced by an op the cache implements.
    fp_vreg: [MAX_VREGS]bool = undefined,
    /// vreg's f64 value can be touched outside the cache: write the GPR home
    /// through at every store.
    fp_escaped: [MAX_VREGS]bool = undefined,
    /// Block that defines each cached vreg.
    fp_def_block: [MAX_VREGS]u16 = undefined,
    /// vreg's last use is a memory store (deref_store/field_store), and the vreg
    /// does not cross a call. The store may then read the value straight out of
    /// its SSE register with a single movq-to-memory, so fpPublish skips the GPR
    /// write-through. The definition and the store need not be in the same
    /// block: a straight-line fall-through that carries no call leaves the SSE
    /// register physically untouched, so the block-boundary drop preserves the
    /// mapping for exactly these vregs whose store sits in the block being
    /// entered. If the register is evicted before the store (by register
    /// pressure inside the block), fpCacheWriteBack writes it home and the
    /// store falls back to the GPR path — the value is never lost.
    fp_store_last_use: [MAX_VREGS]bool = undefined,
    /// Block that holds the last-use store for a vreg flagged fp_store_last_use.
    fp_store_block: [MAX_VREGS]u16 = undefined,
    /// Blocks that contain a call-clobbering op. A call's codegen uses raw SSE
    /// registers outside the cache machinery, so even though the call-site drop
    /// clears the mappings, the registers are physically clobbered. Preserving
    /// a mapping across such a boundary would resurrect a stale register.
    fp_block_has_call: [ir_mod.MAX_BLOCKS_PER_FN]bool = undefined,
    /// Kill switch, kept so the cache can be measured against the GPR path.
    fp_xmm_cache_on: bool = true,
    /// The one loop in this function whose literal factors stay in SSE registers
    /// across its back edge, as the block interval `fp_pin_lo..fp_pin_hi`, with
    /// `fp_pin_lo == 0xFFFF` for none. The loads are emitted in the tails of the
    /// blocks outside the interval that jump into its header, which is what makes
    /// them cost once per entry into the loop instead of once per iteration.
    fp_pin_lo: u16 = 0xFFFF,
    fp_pin_hi: u16 = 0,
    fp_pin_count: u8 = 0,
    fp_pin_vreg: [FP_PIN_MAX]u16 = undefined,
    fp_pin_xmm: [FP_PIN_MAX]u8 = undefined,
    /// The blocks outside the interval that jump into the header.
    fp_pin_preds: [FP_PIN_MAX_PREDS]u16 = undefined,
    fp_pin_npreds: u8 = 0,
    /// The SSE registers the pins occupy, so `fpCacheAcquire` never hands one of
    /// them out as an eviction victim while the loop is being emitted.
    fp_pin_mask: u16 = 0,
    /// True while a block of the pinned interval is being emitted.
    fp_pin_active: bool = false,
    /// Kill switch for the pins, for the same reason as `fp_xmm_cache_on`.
    fp_pin_on: bool = true,
    /// The phi webs of the pinned loop: the register each web keeps its value in,
    /// the member whose home the entry load reads, and the members themselves.
    /// Reserved registers are in `fp_pin_mask` together with the pins, so one
    /// bitmask keeps the cache off both.
    fp_web_count: usize = 0,
    fp_web_reg: [FP_WEB_MAX]u8 = undefined,
    fp_web_entry: [FP_WEB_MAX]u16 = undefined,
    fp_web_nmem: [FP_WEB_MAX]usize = undefined,
    fp_web_mem: [FP_WEB_MAX][FP_WEB_MAX_MEMBERS]u16 = undefined,
    /// Web index per vreg, or NO_WEB. Filled per function by analyzeFpWebs.
    fp_vreg_web: [MAX_VREGS]u8 = undefined,
    /// Per web member: does anything the register cannot serve read this home?
    /// A member read after the loop, or read inside it by an op that goes through
    /// the GPR path, has to be stored on every definition. One that nothing but
    /// the web's own SSE instructions ever reads is not stored at all, which is
    /// what turns the loop's remaining traffic back into arithmetic.
    fp_web_publish: [MAX_VREGS]bool = undefined,
    /// Kill switch for the webs, independent of the pins so that a regression can
    /// be narrowed to one of the two.
    fp_web_on: bool = true,
    /// Linearised position of the instruction being emitted, on the same
    /// numbering the allocator uses for `vreg_last_use`.
    cur_inst_pos: u32 = 0,
    cur_rcx_const: ?i64 = null,
    cur_r11_const: ?i64 = null,
    /// True when the host decodes POPCNT and the module actually uses it, so
    /// emitStartStub knows whether the artifact requires the instruction.
    cpu_popcnt: bool = false,
    uses_popcount: bool = false,
    cpu_simd_dispatch: bool = true,
    uses_simd_dispatch: bool = false,
    cur_shrink_shared: bool = false,
    cur_shrink_ret_vreg: u16 = 0,
    cur_shrink_ret_imm: i64 = 0,
    cur_shrink_ret_is_imm: bool = false,
    cur_shrink_cont_bi: u16 = 0xFFFF,

    deferred_div64: [256]DeferredDiv64 = undefined,
    deferred_div64_count: usize = 0,

    deferred_ptr_cold: [4096]DeferredPtrCold = undefined,
    deferred_ptr_cold_count: usize = 0,
    deferred_bounds: [8192]DeferredBoundsTrap = undefined,
    deferred_bounds_count: usize = 0,

    // Entry register-only parameter tracking for current function
    param_reg_only: [8]bool = @splat(false),
    param_target_vreg: [8]u16 = @splat(0),
    param_load_skip: [8]bool = @splat(false),

    pub fn init(self: *IRCodegen, source: []const u8, module: *const IRModule) void {
        // The instance is a pointer off the heap, so default field values are
        // NOT applied. Counters that gate deferred-emission loops must be
        // cleared explicitly or the loops index the arrays out of bounds.
        self.deferred_ptr_cold_count = 0;
        self.deferred_bounds_count = 0;
        self.deferred_div64_count = 0;
        self.code_len = 0;
        self.overflowed = false;
        self.invalid_reference = false;
        self.rodata_len = 0;
        self.string_count = 0;
        @memset(&self.string_hash_slots, 0);
        // The f64 register cache is cleared here for the same reason: the start
        // stub emits a call before any function has been analysed, and the drop
        // that call triggers has to find an empty cache rather than poison.
        @memset(&self.fp_xmm, NO_XMM);
        @memset(&self.fp_xmm_owner, 0);
        @memset(&self.fp_vreg, false);
        @memset(&self.fp_escaped, false);
        @memset(&self.fp_def_block, 0xFFFF);
        self.fp_xmm_clock = FP_XMM_FIRST;
        self.cur_inst_pos = 0;
        // A bool read out of uninitialised heap memory is not `true`, so the
        // switch has to be set here like everything else above. `LIR_NO_FP_XMM`
        // turns the cache off without a rebuild, which is how the two spellings
        // of a numeric program get compared: same source, same compiler, one
        // environment variable apart.
        self.fp_xmm_cache_on = util.getEnv("LIR_NO_FP_XMM") == null;
        self.fp_pin_on = util.getEnv("LIR_NO_FP_PIN") == null;
        self.fp_web_on = util.getEnv("LIR_NO_FP_WEB") == null;
        self.fp_web_count = 0;
        @memset(&self.fp_vreg_web, NO_WEB);
        self.fp_pin_lo = 0xFFFF;
        self.fp_pin_hi = 0;
        self.fp_pin_count = 0;
        self.fp_pin_npreds = 0;
        self.fp_pin_mask = 0;
        self.fp_pin_active = false;
        @memset(&self.fp_pin_vreg, 0);
        @memset(&self.fp_pin_xmm, NO_XMM);
        @memset(&self.fp_pin_preds, 0xFFFF);
        @memset(&self.fp_web_reg, NO_XMM);
        @memset(&self.fp_web_entry, 0);
        @memset(&self.fp_web_nmem, 0);
        for (&self.fp_web_mem) |*w| @memset(w, 0);
        self.src = source;
        self.ir = module;
        self.fn_count = 0;
        self.printint_offset = 0;
        self.malloc_offset = 0;
        self.free_offset = 0;
        self.split_offset = 0;
        self.array_new_offset = 0;
        self.array_push_offset = 0;
        self.array_get_offset = 0;
        self.array_set_offset = 0;
        self.float_to_str_offset = 0;
        self.str_to_float_offset = 0;
        self.sin_offset = 0;
        self.cos_offset = 0;
        self.sha256_offset = 0;
        self.sha256_k_rodata_off = 0;
        self.exp_sum_consts_rodata_off = 0;
        self.uses_exp_sum = false;
        self.map_new_offset = 0;
        self.map_set_offset = 0;
        self.map_get_offset = 0;
        self.map_has_offset = 0;
        self.map_del_offset = 0;
        self.chan_new_offset = 0;
        self.chan_send_offset = 0;
        self.chan_recv_offset = 0;
        self.assert_fail_offset = 0;
        self.chk_ptr_n_offset = 0;
        self.gemm_f64_offset = 0;
        self.uses_gemm_f64 = false;
        self.vnni_dot_offset = 0;
        self.uses_vnni_dot = false;
        self.ce_head_f64_offset = 0;
        self.uses_ce_head_f64 = false;
        self.swiglu_fwd_offset = 0;
        self.uses_swiglu_fwd = false;
        self.swiglu_bwd_offset = 0;
        self.uses_swiglu_bwd = false;
        self.dwconv1d_fwd_offset = 0;
        self.uses_dwconv1d_fwd = false;
        self.dwconv1d_bwd_offset = 0;
        self.uses_dwconv1d_bwd = false;
        self.win_attn_fwd_offset = 0;
        self.uses_win_attn_fwd = false;
        self.win_attn_bwd_offset = 0;
        self.uses_win_attn_bwd = false;
        self.register_region_offset = 0;
        self.unregister_region_offset = 0;
        self.chk_cfi_offset = 0;
        self.cfi_table_rodata_off = 0;
        self.cfi_target_count = 0;
        self.text_user_start = 0;
        self.text_user_end = 0;
        self.cur_canary_active = false;
        self.cur_rcx_const = null;
        self.cur_r11_const = null;
        self.cur_shrink_shared = false;
        self.cur_shrink_ret_vreg = 0;
        self.cur_shrink_ret_imm = 0;
        self.cur_shrink_ret_is_imm = false;
        self.cur_shrink_cont_bi = 0xFFFF;
        self.uses_popcount = false;
        self.cpu_simd_dispatch = true;
        self.uses_simd_dispatch = false;
        self.cpu_popcnt = hostHasPopcnt();
        self.reloc_count = 0;
    }

    // ═══════════════════════════════════════════════════════════
    // Low-level x86-64 byte emitters
    // ═══════════════════════════════════════════════════════════

    fn emit8(self: *IRCodegen, b: u8) void {
        if (self.overflowed) return;
        if (@as(usize, self.code_len) >= self.code.len) {
            self.overflowed = true;
            return;
        }
        self.code[self.code_len] = b;
        self.code_len += 1;
    }

    fn emitBytes(self: *IRCodegen, bytes: []const u8) void {
        for (bytes) |b| self.emit8(b);
    }

    fn emit32(self: *IRCodegen, v: u32) void {
        if (self.overflowed) return;
        if (self.code.len - @as(usize, self.code_len) < 4) {
            self.overflowed = true;
            return;
        }
        // One unaligned store instead of four byte stores — byte-identical
        // output, fewer instructions on the compile path.
        std.mem.writeInt(u32, self.code[self.code_len..][0..4], v, .little);
        self.code_len += 4;
    }

    fn emit64(self: *IRCodegen, v: u64) void {
        if (self.overflowed) return;
        if (self.code.len - @as(usize, self.code_len) < 8) {
            self.overflowed = true;
            return;
        }
        std.mem.writeInt(u64, self.code[self.code_len..][0..8], v, .little);
        self.code_len += 8;
    }

    fn emitRex(self: *IRCodegen, reg: u8, rm: u8) void {
        var rex: u8 = 0x48;
        if (reg >= 8) rex |= 0x04;
        if (rm >= 8) rex |= 0x01;
        self.emit8(rex);
    }

    fn emitModRM(self: *IRCodegen, mod: u8, reg: u8, rm: u8) void {
        self.emit8((mod << 6) | ((reg & 7) << 3) | (rm & 7));
    }

    fn mov64imm(self: *IRCodegen, dst: u8, imm: u64) void {
        if (imm == 0) {
            self.xorReg(dst, dst);
            return;
        }
        const signed_imm: i64 = @bitCast(imm);
        if (signed_imm >= 0 and signed_imm <= std.math.maxInt(i32)) {
            // 32-bit mov zero-extends to 64-bit in 5-6 bytes (no REX.W)
            if (dst >= 8) self.emit8(0x41);
            self.emit8(0xB8 + (dst & 7));
            self.emit32(@intCast(@as(u64, imm)));
            return;
        }
        if (signed_imm >= std.math.minInt(i32) and signed_imm <= std.math.maxInt(i32)) {
            self.emit8(if (dst >= 8) 0x49 else 0x48);
            self.emit8(0xC7);
            self.emit8(0xC0 | (dst & 7));
            self.emit32(@bitCast(@as(i32, @intCast(signed_imm))));
            return;
        }
        self.emit8(if (dst >= 8) 0x49 else 0x48);
        self.emit8(0xB8 + (dst & 7));
        self.emit64(imm);
    }

    fn pushReg(self: *IRCodegen, r: u8) void {
        if (r >= 8) self.emit8(0x41);
        self.emit8(0x50 + (r & 7));
    }

    fn popReg(self: *IRCodegen, r: u8) void {
        if (r >= 8) self.emit8(0x41);
        self.emit8(0x58 + (r & 7));
    }

    fn emitNegReg(self: *IRCodegen, reg: u8) void {
        self.emit8(if (reg >= 8) 0x49 else 0x48);
        self.emit8(0xF7);
        self.emit8(0xD8 | (reg & 7)); // NEG r/m64 (F7 /3)
    }

    fn emitCmovRegReg(self: *IRCodegen, dst: u8, src: u8, cc: u8) void {
        self.emitRex(dst, src);
        self.emit8(0x0F);
        self.emit8(0x40 | cc);
        self.emitModRM(3, dst, src);
    }

    fn movRegReg(self: *IRCodegen, dst: u8, src: u8) void {
        if (dst == src) return;
        self.emitRex(src, dst);
        self.emit8(0x89);
        self.emitModRM(3, src, dst);
    }

    fn xorReg(self: *IRCodegen, dst: u8, src: u8) void {
        if (dst == src and dst < 8) {
            self.emit8(0x31);
            self.emitModRM(3, src, dst);
            return;
        }
        var rex: u8 = 0x40;
        if (src >= 8) rex |= 0x04;
        if (dst >= 8) rex |= 0x01;
        if (rex != 0x40) self.emit8(rex);
        self.emit8(0x31);
        self.emitModRM(3, src, dst);
    }

    fn syscallInst(self: *IRCodegen) void {
        self.emit8(0x0F);
        self.emit8(0x05);
    }

    fn subRspImm(self: *IRCodegen, imm: u32) void {
        if (imm == 0) return;
        if (imm <= 127) {
            self.emit8(0x48);
            self.emit8(0x83);
            self.emit8(0xEC);
            self.emit8(@intCast(imm));
        } else {
            self.emit8(0x48);
            self.emit8(0x81);
            self.emit8(0xEC);
            self.emit32(imm);
        }
    }

    fn addRspImm(self: *IRCodegen, imm: u32) void {
        if (imm == 0) return;
        if (imm <= 127) {
            self.emit8(0x48);
            self.emit8(0x83);
            self.emit8(0xC4);
            self.emit8(@intCast(imm));
        } else {
            self.emit8(0x48);
            self.emit8(0x81);
            self.emit8(0xC4);
            self.emit32(imm);
        }
    }

    fn emitLeaRegDisp(self: *IRCodegen, dst: u8, base: u8, disp: i32) void {
        self.emitRex(dst, base);
        self.emit8(0x8D);
        if (disp == 0 and (base & 7) != 5 and (base & 7) != 4) {
            self.emitModRM(0, dst, base);
        } else if (disp >= -128 and disp <= 127) {
            self.emitModRM(1, dst, base);
            if ((base & 7) == 4) self.emit8(0x24);
            self.emit8(@intCast(disp & 0xFF));
        } else {
            self.emitModRM(2, dst, base);
            if ((base & 7) == 4) self.emit8(0x24);
            self.emit32(@bitCast(disp));
        }
    }

    fn emitAluRegImm32(self: *IRCodegen, subop: u8, reg: u8, imm: i32) void {
        self.emit8(if (reg >= 8) 0x49 else 0x48);
        if (imm >= -128 and imm <= 127) {
            self.emit8(0x83);
            self.emit8(0xC0 | ((subop & 7) << 3) | (reg & 7));
            self.emit8(@bitCast(@as(i8, @intCast(imm))));
        } else {
            self.emit8(0x81);
            self.emit8(0xC0 | ((subop & 7) << 3) | (reg & 7));
            self.emit32(@bitCast(imm));
        }
    }

    fn emitCmpRegImm32(self: *IRCodegen, reg: u8, imm: i32) void {
        self.emitAluRegImm32(7, reg, imm);
    }

    fn loadSlotToReg(self: *IRCodegen, reg: u8, slot: u32) void {
        const eff_slot: u32 = slot + @as(u32, if (self.cur_canary_active) 1 else 0);
        const disp: i32 = -@as(i32, @intCast(eff_slot)) * 8;
        self.emitRex(reg, 5);
        self.emit8(0x8B);
        if (disp >= -128 and disp <= 127) {
            self.emit8(0x45 | ((reg & 7) << 3));
            self.emit8(@intCast(disp & 0xFF));
        } else {
            self.emit8(0x85 | ((reg & 7) << 3));
            self.emit32(@bitCast(disp));
        }
    }

    fn storeRegToSlot(self: *IRCodegen, reg: u8, slot: u32) void {
        const eff_slot: u32 = slot + @as(u32, if (self.cur_canary_active) 1 else 0);
        const disp: i32 = -@as(i32, @intCast(eff_slot)) * 8;
        self.emitRex(reg, 5);
        self.emit8(0x89);
        if (disp >= -128 and disp <= 127) {
            self.emit8(0x45 | ((reg & 7) << 3));
            self.emit8(@intCast(disp & 0xFF));
        } else {
            self.emit8(0x85 | ((reg & 7) << 3));
            self.emit32(@bitCast(disp));
        }
    }

    fn leaSlotToReg(self: *IRCodegen, reg: u8, slot: u32) void {
        const eff_slot: u32 = slot + @as(u32, if (self.cur_canary_active) 1 else 0);
        const disp: i32 = -@as(i32, @intCast(eff_slot)) * 8;
        self.emitRex(reg, 5);
        self.emit8(0x8D);
        if (disp >= -128 and disp <= 127) {
            self.emit8(0x45 | ((reg & 7) << 3));
            self.emit8(@intCast(disp & 0xFF));
        } else {
            self.emit8(0x85 | ((reg & 7) << 3));
            self.emit32(@bitCast(disp));
        }
    }

    // ═══════════════════════════════════════════════════════════
    // Relocation recording helpers
    // ═══════════════════════════════════════════════════════════

    fn addReloc(self: *IRCodegen, r: Reloc) u32 {
        if (self.reloc_count >= self.relocs.len) {
            self.overflowed = true;
            return 0;
        }
        const idx = self.reloc_count;
        self.relocs[idx] = r;
        self.reloc_count += 1;
        return idx;
    }

    fn emitJmpReloc(self: *IRCodegen, target_kind: TargetKind, target_id: u32, fn_idx: u32) u32 {
        const op_pos = self.code_len;
        self.emit8(0xE9);
        self.emit32(0);
        return self.addReloc(.{
            .kind = .jmp32,
            .opcode_pos = op_pos,
            .instr_len = 5,
            .target_kind = target_kind,
            .target_id = target_id,
            .fn_idx = fn_idx,
        });
    }

    fn emitJccReloc(self: *IRCodegen, cc: u8, target_kind: TargetKind, target_id: u32, fn_idx: u32) u32 {
        const op_pos = self.code_len;
        self.emit8(0x0F);
        self.emit8(0x80 | (cc & 0x0F));
        self.emit32(0);
        return self.addReloc(.{
            .kind = .jcc32,
            .opcode_pos = op_pos,
            .instr_len = 6,
            .cc = cc & 0x0F,
            .target_kind = target_kind,
            .target_id = target_id,
            .fn_idx = fn_idx,
        });
    }

    fn emitCallReloc(self: *IRCodegen, target_kind: TargetKind, target_id: u32) void {
        // Safety net for the helper calls emitted inside an arm that is not
        // itself call-clobbering. By the time control gets here the arm's own
        // drop has usually already run, so this is normally a no-op; the runtime
        // routines it targets stay inside xmm0..xmm3 in any case.
        self.fpCacheDropAll(0xFFFF, 0xFFFF, true);
        const op_pos = self.code_len;
        self.emit8(0xE8);
        self.emit32(0);
        _ = self.addReloc(.{
            .kind = .call32,
            .opcode_pos = op_pos,
            .instr_len = 5,
            .target_kind = target_kind,
            .target_id = target_id,
        });
    }

    fn leaRipRodata(self: *IRCodegen, dst: u8, string_idx: u32) void {
        const op_pos = self.code_len;
        self.emit8(if (dst >= 8) 0x4C else 0x48);
        self.emit8(0x8D);
        self.emit8(0x05 | ((dst & 7) << 3));
        self.emit32(0);
        _ = self.addReloc(.{
            .kind = .rip_rodata,
            .opcode_pos = op_pos,
            .instr_len = 7,
            .target_kind = .rodata,
            .target_id = self.string_offsets[string_idx],
        });
    }

    fn leaRipRodataOffset(self: *IRCodegen, dst: u8, rodata_off: u32) void {
        const op_pos = self.code_len;
        self.emit8(if (dst >= 8) 0x4C else 0x48);
        self.emit8(0x8D);
        self.emit8(0x05 | ((dst & 7) << 3));
        self.emit32(0);
        _ = self.addReloc(.{
            .kind = .rip_rodata,
            .opcode_pos = op_pos,
            .instr_len = 7,
            .target_kind = .rodata,
            .target_id = rodata_off,
        });
    }

    fn leaRipCodeBase(self: *IRCodegen, dst: u8) void {
        const op_pos = self.code_len;
        self.emit8(if (dst >= 8) 0x4C else 0x48);
        self.emit8(0x8D);
        self.emit8(0x05 | ((dst & 7) << 3));
        self.emit32(0);
        _ = self.addReloc(.{
            .kind = .rip_code,
            .opcode_pos = op_pos,
            .instr_len = 7,
            .target_kind = .code_offset,
            .target_id = 0,
        });
    }

    fn leaRipFn(self: *IRCodegen, dst: u8, fn_idx: u32) void {
        const op_pos = self.code_len;
        self.emit8(if (dst >= 8) 0x4C else 0x48);
        self.emit8(0x8D);
        self.emit8(0x05 | ((dst & 7) << 3));
        self.emit32(0);
        _ = self.addReloc(.{
            .kind = .rip_code,
            .opcode_pos = op_pos,
            .instr_len = 7,
            .target_kind = .fn_call,
            .target_id = fn_idx,
        });
    }

    fn leaRipSpecial(self: *IRCodegen, dst: u8, target_kind: TargetKind) void {
        const op_pos = self.code_len;
        self.emit8(if (dst >= 8) 0x4C else 0x48);
        self.emit8(0x8D);
        self.emit8(0x05 | ((dst & 7) << 3));
        self.emit32(0);
        _ = self.addReloc(.{
            .kind = .rip_code,
            .opcode_pos = op_pos,
            .instr_len = 7,
            .target_kind = target_kind,
            .target_id = 0,
        });
    }

    // ═══════════════════════════════════════════════════════════
    // Unified 8-byte-aligned .rodata string table: [u64 len][bytes][0x00]
    // ═══════════════════════════════════════════════════════════

    fn addString(self: *IRCodegen, str: []const u8) u32 {
        if (self.overflowed) return 0;
        const hash = stringHash(str);
        const mask: usize = self.string_hash_slots.len - 1;
        var bucket: usize = @intCast(hash & mask);
        while (true) {
            const entry = self.string_hash_slots[bucket];
            if (entry == 0) break;
            const idx: usize = @as(usize, entry) - 1;
            if (idx >= self.string_count) {
                self.overflowed = true;
                return 0;
            }
            const off: usize = self.string_offsets[idx];
            const len: usize = self.string_lens[idx];
            if (self.string_hashes[idx] == hash and len == str.len and
                off <= self.rodata_len and len <= self.rodata_len - off and
                std.mem.eql(u8, self.rodata[off..][0..len], str))
            {
                return @intCast(idx);
            }
            bucket = (bucket + 1) & mask;
        }

        const aligned_hdr: usize = (@as(usize, self.rodata_len) + 7) & ~@as(usize, 7);
        const needed: usize = (aligned_hdr - @as(usize, self.rodata_len)) + 8 + str.len + 1;
        if (@as(usize, self.string_count) >= self.string_offsets.len or
            needed > self.rodata.len - @as(usize, self.rodata_len))
        {
            self.overflowed = true;
            return 0;
        }
        while (self.rodata_len < aligned_hdr) {
            self.rodata[self.rodata_len] = 0;
            self.rodata_len += 1;
        }
        std.mem.writeInt(u64, self.rodata[self.rodata_len..][0..8], @intCast(str.len), .little);
        self.rodata_len += 8;

        const idx = self.string_count;
        const bytes_off = self.rodata_len;
        @memcpy(self.rodata[@as(usize, bytes_off)..][0..str.len], str);
        self.rodata[@as(usize, bytes_off) + str.len] = 0;
        self.rodata_len += @intCast(str.len + 1);

        self.string_offsets[idx] = bytes_off;
        self.string_lens[idx] = @intCast(str.len);
        self.string_hashes[idx] = hash;

        bucket = @intCast(hash & mask);
        while (self.string_hash_slots[bucket] != 0) : (bucket = (bucket + 1) & mask) {}
        self.string_hash_slots[bucket] = @intCast(idx + 1);
        self.string_count += 1;
        return idx;
    }

    // ═══════════════════════════════════════════════════════════
    // Constant Immediate Analysis + Linear-scan regalloc
    // ═══════════════════════════════════════════════════════════

    fn isCallClobberingOp(op: IROp) bool {
        return switch (op) {
            .call,
            .call_indirect,
            .call_print,
            .call_println,
            .call_print_int,
            .call_print_float,
            .call_println_float,
            .call_float_to_string,
            .call_string_to_float,
            .call_floor,
            .call_ceil,
            .call_round,
            .call_sin,
            .call_cos,
            .call_atomic_add,
            .call_atomic_cas,
            // These call into a runtime routine that loads the data-page
            // pointer into r10, which is a live vreg register here
            // (ALL_ALLOC_REGS[0]). Without listing them, a vreg parked in r10
            // is silently destroyed across the call.
            .register_region,
            .unregister_region,
            // `gemm_f64` calls the out-of-line AVX2/scalar kernel, which uses
            // the caller-saved GPRs, the whole YMM/XMM file, and loads the
            // data-page pointer into r10 (ALL_ALLOC_REGS[0]).
            .gemm_f64,
            // @vnni_dot_u8_i8 calls the dispatched VNNI/scalar blob: same
            // clobber set as @gemm_f64 (caller-saved GPRs, the SSE file, r10).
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
            .call_random_u64,
            .call_random_bytes,
            .call_secure_zero,
            .call_const_time_eq,
            .call_getenv,
            .call_sleep_ms,
            .call_printptr,
            .call_exit,
            .call_panic,
            .call_syscall,
            .call_memcpy,
            .call_memset,
            .call_sha256,
            .call_vec_axpy,
            .call_vec_dot,
            .call_vec_exp_sum,
            .call_malloc,
            .call_free,
            // A span guard calls __lir_chk_ptr_n, so it clobbers the SSE file
            // exactly like any other call. Listing it here keeps the codegen's
            // fpCacheDropAll and the allocator's vreg_crosses_call (which share
            // this predicate) consistent for guards placed inline (section
            // 18.4), not only in their own block.
            .bounds_hoist_guard,
            .call_array_new,
            .call_array_push,
            .call_array_get,
            .call_array_set,
            .call_array_free,
            .call_string_new,
            .call_string_sub,
            .call_string_slice,
            .call_string_char_at,
            .call_string_eq,
            .call_string_concat,
            .call_string_split,
            .call_int_to_string,
            .call_string_to_int,
            .call_open,
            .call_read,
            .call_write,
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
            .call_argv,
            .call_time_ns,
            .call_work_item_id,
            .call_local_id,
            .call_group_id,
            .call_barrier,
            .call_map_len,
            => true,
            else => false,
        };
    }

    fn emitCmpRegAbs(self: *IRCodegen, reg: u8, abs_addr: u32) void {
        self.emit8(if (reg >= 8) 0x4C else 0x48);
        self.emit8(0x3B);
        self.emit8(@as(u8, ((reg & 7) << 3)) | 0x04);
        self.emit8(0x25);
        self.emit32(abs_addr);
    }

    fn emitLeaRegIdxScaleDisp(self: *IRCodegen, dst: u8, base: u8, idx: u8, scale_log2: u2, disp: i32) void {
        std.debug.assert(idx != 4);
        var rex: u8 = 0x48;
        if (dst >= 8) rex |= 0x04;
        if (idx >= 8) rex |= 0x02;
        if (base >= 8) rex |= 0x01;
        self.emit8(rex);
        self.emit8(0x8D);
        if (disp == 0 and (base & 7) != 5) {
            self.emit8(0x04 | ((dst & 7) << 3));
            self.emit8((@as(u8, scale_log2) << 6) | ((idx & 7) << 3) | (base & 7));
        } else if (disp >= -128 and disp <= 127) {
            self.emit8(0x44 | ((dst & 7) << 3));
            self.emit8((@as(u8, scale_log2) << 6) | ((idx & 7) << 3) | (base & 7));
            self.emit8(@bitCast(@as(i8, @intCast(disp))));
        } else {
            self.emit8(0x84 | ((dst & 7) << 3));
            self.emit8((@as(u8, scale_log2) << 6) | ((idx & 7) << 3) | (base & 7));
            self.emit32(@bitCast(disp));
        }
    }

    fn emitLeaRegIdxScale(self: *IRCodegen, dst: u8, base: u8, idx: u8, scale_log2: u2) void {
        self.emitLeaRegIdxScaleDisp(dst, base, idx, scale_log2, 0);
    }

    fn emitMemLoadIdxScaleDisp(self: *IRCodegen, dst: u8, base: u8, idx: u8, scale_log2: u2, disp: i32) void {
        std.debug.assert(idx != 4);
        var rex: u8 = 0x48;
        if (dst >= 8) rex |= 0x04;
        if (idx >= 8) rex |= 0x02;
        if (base >= 8) rex |= 0x01;
        self.emit8(rex);
        self.emit8(0x8B);
        if (disp == 0 and (base & 7) != 5) {
            self.emit8(0x04 | ((dst & 7) << 3));
            self.emit8((@as(u8, scale_log2) << 6) | ((idx & 7) << 3) | (base & 7));
        } else if (disp >= -128 and disp <= 127) {
            self.emit8(0x44 | ((dst & 7) << 3));
            self.emit8((@as(u8, scale_log2) << 6) | ((idx & 7) << 3) | (base & 7));
            self.emit8(@bitCast(@as(i8, @intCast(disp))));
        } else {
            self.emit8(0x84 | ((dst & 7) << 3));
            self.emit8((@as(u8, scale_log2) << 6) | ((idx & 7) << 3) | (base & 7));
            self.emit32(@bitCast(disp));
        }
    }

    /// `mov [base + idx*scale + disp], src` - the store twin of
    /// emitMemLoadIdxScaleDisp. Same SIB rules: rsp can never be the index, and
    /// rbp/r13 as the base forces the mod=01 form with a zero disp8.
    fn emitMemStoreIdxScaleDisp(self: *IRCodegen, base: u8, idx: u8, scale_log2: u2, disp: i32, src: u8) void {
        std.debug.assert(idx != 4);
        var rex: u8 = 0x48;
        if (src >= 8) rex |= 0x04;
        if (idx >= 8) rex |= 0x02;
        if (base >= 8) rex |= 0x01;
        self.emit8(rex);
        self.emit8(0x89);
        if (disp == 0 and (base & 7) != 5) {
            self.emit8(0x04 | ((src & 7) << 3));
            self.emit8((@as(u8, scale_log2) << 6) | ((idx & 7) << 3) | (base & 7));
        } else if (disp >= -128 and disp <= 127) {
            self.emit8(0x44 | ((src & 7) << 3));
            self.emit8((@as(u8, scale_log2) << 6) | ((idx & 7) << 3) | (base & 7));
            self.emit8(@bitCast(@as(i8, @intCast(disp))));
        } else {
            self.emit8(0x84 | ((src & 7) << 3));
            self.emit8((@as(u8, scale_log2) << 6) | ((idx & 7) << 3) | (base & 7));
            self.emit32(@bitCast(disp));
        }
    }
    fn emitNopPadding(self: *IRCodegen, pad: usize) void {
        var p = pad;
        while (p > 0) {
            switch (p) {
                1 => {
                    self.emit8(0x90);
                    p -= 1;
                },
                2 => {
                    self.emit8(0x66);
                    self.emit8(0x90);
                    p -= 2;
                },
                3 => {
                    self.emit8(0x0F);
                    self.emit8(0x1F);
                    self.emit8(0x00);
                    p -= 3;
                },
                4 => {
                    self.emit8(0x0F);
                    self.emit8(0x1F);
                    self.emit8(0x40);
                    self.emit8(0x00);
                    p -= 4;
                },
                5 => {
                    self.emit8(0x0F);
                    self.emit8(0x1F);
                    self.emit8(0x44);
                    self.emit8(0x00);
                    self.emit8(0x00);
                    p -= 5;
                },
                6 => {
                    self.emit8(0x66);
                    self.emit8(0x0F);
                    self.emit8(0x1F);
                    self.emit8(0x44);
                    self.emit8(0x00);
                    self.emit8(0x00);
                    p -= 6;
                },
                7 => {
                    self.emit8(0x0F);
                    self.emit8(0x1F);
                    self.emit8(0x80);
                    self.emit8(0x00);
                    self.emit8(0x00);
                    self.emit8(0x00);
                    self.emit8(0x00);
                    p -= 7;
                },
                else => {
                    self.emit8(0x0F);
                    self.emit8(0x1F);
                    self.emit8(0x84);
                    self.emit8(0x00);
                    self.emit8(0x00);
                    self.emit8(0x00);
                    self.emit8(0x00);
                    self.emit8(0x00);
                    p -= 8;
                },
            }
        }
    }

    fn emitMemLoadByte(self: *IRCodegen, dst: u8, base: u8) void {
        self.emitRex(dst, base);
        self.emit8(0x0F);
        self.emit8(0xB6);
        if ((base & 7) == 5) {
            self.emitModRM(1, dst, base);
            self.emit8(0);
        } else {
            self.emitModRM(0, dst, base);
            if ((base & 7) == 4) self.emit8(0x24);
        }
    }

    fn emitMemStoreByte(self: *IRCodegen, base: u8, src: u8) void {
        var rex: u8 = 0x40;
        if (src >= 8) rex |= 0x04;
        if (base >= 8) rex |= 0x01;
        if (rex != 0x40 or (src >= 4 and src <= 7)) self.emit8(rex);
        self.emit8(0x88);
        if ((base & 7) == 5) {
            self.emitModRM(1, src, base);
            self.emit8(0);
        } else {
            self.emitModRM(0, src, base);
            if ((base & 7) == 4) self.emit8(0x24);
        }
    }

    /// `movzbl disp(base,index,scale), dst` - the folded byte load. REX.W is
    /// what makes the zero-extension 64-bit wide, and REX.R/X/B reach r8..r15;
    /// the source is a memory operand, so the legacy high-byte registers
    /// (ah/ch/dh/bh, which an REX-less encoding would select for 4..7) cannot
    /// appear here.
    fn emitMemLoadByteIdxScaleDisp(self: *IRCodegen, dst: u8, base: u8, idx: u8, scale_log2: u2, disp: i32) void {
        std.debug.assert(idx != 4);
        var rex: u8 = 0x48; // REX.W: movzbl zero-extends all the way to 64 bits
        if (dst >= 8) rex |= 0x04;
        if (idx >= 8) rex |= 0x02;
        if (base >= 8) rex |= 0x01;
        self.emit8(rex);
        self.emit8(0x0F);
        self.emit8(0xB6);
        if (disp == 0 and (base & 7) != 5) {
            self.emit8(0x04 | ((dst & 7) << 3));
            self.emit8((@as(u8, scale_log2) << 6) | ((idx & 7) << 3) | (base & 7));
        } else if (disp >= -128 and disp <= 127) {
            self.emit8(0x44 | ((dst & 7) << 3));
            self.emit8((@as(u8, scale_log2) << 6) | ((idx & 7) << 3) | (base & 7));
            self.emit8(@bitCast(@as(i8, @intCast(disp))));
        } else {
            self.emit8(0x84 | ((dst & 7) << 3));
            self.emit8((@as(u8, scale_log2) << 6) | ((idx & 7) << 3) | (base & 7));
            self.emit32(@bitCast(disp));
        }
    }

    /// `movb src, disp(base,index,scale)` - the store twin. Here `src` *is* an
    /// 8-bit register operand, so REX is emitted unconditionally: without it a
    /// `src` of 4..7 would store ah/ch/dh/bh instead of spl/bpl/sil/dil.
    fn emitMemStoreByteIdxScaleDisp(self: *IRCodegen, base: u8, idx: u8, scale_log2: u2, disp: i32, src: u8) void {
        std.debug.assert(idx != 4);
        var rex: u8 = 0x40;
        if (src >= 8) rex |= 0x04;
        if (idx >= 8) rex |= 0x02;
        if (base >= 8) rex |= 0x01;
        self.emit8(rex);
        self.emit8(0x88);
        if (disp == 0 and (base & 7) != 5) {
            self.emit8(0x04 | ((src & 7) << 3));
            self.emit8((@as(u8, scale_log2) << 6) | ((idx & 7) << 3) | (base & 7));
        } else if (disp >= -128 and disp <= 127) {
            self.emit8(0x44 | ((src & 7) << 3));
            self.emit8((@as(u8, scale_log2) << 6) | ((idx & 7) << 3) | (base & 7));
            self.emit8(@bitCast(@as(i8, @intCast(disp))));
        } else {
            self.emit8(0x84 | ((src & 7) << 3));
            self.emit8((@as(u8, scale_log2) << 6) | ((idx & 7) << 3) | (base & 7));
            self.emit32(@bitCast(disp));
        }
    }

    /// `movb $imm8, disp(base,index,scale)` - a byte store of a constant with a
    /// folded address, which is what a buffer-clearing loop wants: one
    /// instruction, no register holding the value and none holding the address.
    fn emitMemStoreByteImmIdxScaleDisp(self: *IRCodegen, base: u8, idx: u8, scale_log2: u2, disp: i32, imm8: u8) void {
        std.debug.assert(idx != 4);
        var rex: u8 = 0x40;
        if (idx >= 8) rex |= 0x02;
        if (base >= 8) rex |= 0x01;
        self.emit8(rex);
        self.emit8(0xC6);
        if (disp == 0 and (base & 7) != 5) {
            self.emit8(0x04); // ModRM mod=00 reg=0 rm=SIB
            self.emit8((@as(u8, scale_log2) << 6) | ((idx & 7) << 3) | (base & 7));
        } else if (disp >= -128 and disp <= 127) {
            self.emit8(0x44);
            self.emit8((@as(u8, scale_log2) << 6) | ((idx & 7) << 3) | (base & 7));
            self.emit8(@bitCast(@as(i8, @intCast(disp))));
        } else {
            self.emit8(0x84);
            self.emit8((@as(u8, scale_log2) << 6) | ((idx & 7) << 3) | (base & 7));
            self.emit32(@bitCast(disp));
        }
        self.emit8(imm8);
    }

    fn emitMemStoreByteImm(self: *IRCodegen, base: u8, imm8: u8) void {
        if (base >= 8) self.emit8(0x41);
        self.emit8(0xC6);
        if ((base & 7) == 5) {
            self.emitModRM(1, 0, base);
            self.emit8(0);
        } else {
            self.emitModRM(0, 0, base);
            if ((base & 7) == 4) self.emit8(0x24);
        }
        self.emit8(imm8);
    }

    fn emitMemLoadU32(self: *IRCodegen, dst: u8, base: u8) void {
        var rex: u8 = 0x40;
        if (dst >= 8) rex |= 0x04;
        if (base >= 8) rex |= 0x01;
        if (rex != 0x40) self.emit8(rex);
        self.emit8(0x8B);
        if ((base & 7) == 5) {
            self.emitModRM(1, dst, base);
            self.emit8(0);
        } else {
            self.emitModRM(0, dst, base);
            if ((base & 7) == 4) self.emit8(0x24);
        }
    }

    fn emitMemStoreU32(self: *IRCodegen, base: u8, src: u8) void {
        var rex: u8 = 0x40;
        if (src >= 8) rex |= 0x04;
        if (base >= 8) rex |= 0x01;
        if (rex != 0x40) self.emit8(rex);
        self.emit8(0x89);
        if ((base & 7) == 5) {
            self.emitModRM(1, src, base);
            self.emit8(0);
        } else {
            self.emitModRM(0, src, base);
            if ((base & 7) == 4) self.emit8(0x24);
        }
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

    fn foldedAccessAddress(inst: IRInst) u16 {
        return switch (inst.op) {
            .call_read_byte, .call_write_byte, .call_read_u64, .call_write_u64 => if (inst.arg_count >= 1) inst.args[0] else 0,
            .deref_load, .deref_store => inst.src1,
            else => 0,
        };
    }

    fn foldedAccessValue(inst: IRInst) u16 {
        return switch (inst.op) {
            .call_write_byte, .call_write_u64 => if (inst.arg_count >= 2) inst.args[1] else 0,
            .deref_store => inst.src2,
            else => 0,
        };
    }

    /// `instReadsVreg`, extended with the operands a planned address fold moves
    /// to the access site. The folded memory operand reads its base and index
    /// where the access sits, not where the pointer expression it replaced sat;
    /// those vregs are not explicit operands of a dereference or builtin access.
    /// The live-range builder has the same exception for the same reason.
    fn instReadsVregFolded(self: *const IRCodegen, inst: IRInst, v: u16) bool {
        if (v == 0) return false;
        if (instReadsVreg(inst, v)) return true;
        // Which accesses can fold is decided once in planAddrFolds. Testing the
        // shared address table means liveness and emission cannot disagree.
        const fa = foldedAccessAddress(inst);
        if (fa > 0 and fa < MAX_VREGS and self.vreg_fold_base[fa] != 0) {
            if (self.vreg_fold_base[fa] == v or self.vreg_fold_idx[fa] == v) return true;
        }
        return false;
    }

    fn fitsI32NonMin(imm: i64) bool {
        return imm > std.math.minInt(i32) and imm <= std.math.maxInt(i32);
    }

    fn isFoldableRhsBinOp(op: IROp) bool {
        return switch (op) {
            .add,
            .sub,
            .mul,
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
            => true,
            else => false,
        };
    }

    fn isShiftOp(op: IROp) bool {
        return op == .shl or op == .shr or op == .ushr;
    }

    fn analyzeElidedConsts(self: *IRCodegen, ir_fn: *const IRFn) void {
        // Only vregs of the function being compiled are ever inspected below and
        // by the register allocator, so the resets cover `vreg_count` instead of
        // all 4096 slots (this runs for every function in the module).
        const nv: usize = @min(@as(usize, ir_fn.vreg_count) + 2, MAX_VREGS);
        @memset(self.vreg_const_known[0..nv], false);
        @memset(self.vreg_const_imm[0..nv], 0);
        @memset(self.vreg_elided_const[0..nv], false);
        @memset(self.vreg_keep_const_reg[0..nv], false);
        @memset(self.vreg_keep_const_dup[0..nv], 0);
        @memset(self.vreg_def_cnt[0..nv], 0);

        for (0..ir_fn.block_count) |bi| {
            const blk = &ir_fn.blocks[bi];
            for (0..blk.inst_count) |ii| {
                const inst = blk.insts[ii];
                if (inst.dest > 0 and inst.dest < MAX_VREGS) {
                    self.vreg_def_cnt[inst.dest] = self.vreg_def_cnt[inst.dest] +| 1;
                    if (inst.op == .const_int) {
                        self.vreg_const_known[inst.dest] = true;
                        self.vreg_const_imm[inst.dest] = inst.imm;
                    }
                }
            }
        }

        // All IR operands are verifier-bounded by vreg_count. Initialize only
        // this function's live prefix instead of clearing 8192 entries per
        // local table for every function in the module.
        var use_cnt: [MAX_VREGS]u16 = undefined;
        var non_foldable: [MAX_VREGS]bool = undefined;
        var keep_const_vregs: [MAX_VREGS]u16 = undefined;
        @memset(use_cnt[0..nv], 0);
        @memset(non_foldable[0..nv], false);
        var keep_n: usize = 0;

        for (0..nv) |v| {
            if (self.vreg_def_cnt[v] != 1) self.vreg_const_known[v] = false;
        }

        // A division by a constant is lowered to a multiply, but only when the
        // divisor's defining instruction is visible. Out-of-SSA code (and the
        // unroller) leave trivial copies such as `v25 = copy v20` in front of a
        // constant; without this the divisor looked unknown and code generation
        // emitted a full idiv plus guards instead of the multiply. Follow those
        // copies so the cheaper lowering still applies.
        {
            // Indexed by vreg, so it must track MAX_VREGS, not a 4096 guess.
            var copy_src: [MAX_VREGS]u16 = undefined;
            @memset(&copy_src, 0);
            for (0..ir_fn.block_count) |bi| {
                const blk = &ir_fn.blocks[bi];
                for (0..blk.inst_count) |ii| {
                    const inst = blk.insts[ii];
                    if (inst.op != .copy) continue;
                    if (inst.dest == 0 or inst.dest >= MAX_VREGS) continue;
                    if (inst.src1 == 0 or inst.src1 >= MAX_VREGS or inst.src1 == inst.dest) continue;
                    copy_src[inst.dest] = inst.src1;
                }
            }
            for (0..nv) |v| {
                if (copy_src[v] == 0 or self.vreg_def_cnt[v] != 1) continue;
                var cur: u16 = copy_src[v];
                var steps: u8 = 0;
                while (steps < 8 and self.vreg_def_cnt[cur] == 1 and !self.vreg_const_known[cur] and copy_src[cur] != 0) : (steps += 1) {
                    cur = copy_src[cur];
                }
                if (self.vreg_const_known[cur]) {
                    self.vreg_const_known[v] = true;
                    self.vreg_const_imm[v] = self.vreg_const_imm[cur];
                }
            }
        }

        // Constants that are re-materialised on every loop iteration are worth a
        // register even when they appear only once statically. Two cheap facts
        // are needed for that: which blocks are inside a loop, and whether the
        // constant is passed to a call (a call-clobbered register cannot hold a
        // value across a call, so pinning such a constant would spend one of the
        // five callee-saved registers on a value that is live for a few
        // instructions - that is how `@sqrt(9.0)` style literals ended up
        // evicting live values).
        var block_in_loop: [ir_mod.MAX_BLOCKS_PER_FN]bool = undefined;
        @memset(block_in_loop[0..ir_fn.block_count], false);
        for (0..ir_fn.block_count) |bi| {
            const blk = &ir_fn.blocks[bi];
            if (blk.inst_count == 0) continue;
            const term = blk.insts[blk.inst_count - 1];
            var back: [2]u16 = .{ 0xFFFF, 0xFFFF };
            if (term.op == .jump and term.target_block <= bi) back[0] = term.target_block;
            if (term.op == .cond_jump) {
                if (term.target_block <= bi) back[0] = term.target_block;
                if (term.alt_block <= bi) back[1] = term.alt_block;
            }
            for (back) |bt| {
                if (bt == 0xFFFF or bt >= ir_fn.block_count) continue;
                var lb: u32 = bt;
                while (lb <= bi) : (lb += 1) block_in_loop[lb] = true;
            }
        }
        var used_in_loop: [MAX_VREGS]bool = undefined;
        var used_as_call_arg: [MAX_VREGS]bool = undefined;
        // True while every use seen so far is `d = copy v`. A copy loads its
        // source straight into the destination's register, so an elided
        // constant materialises there with one `movabs` - exactly the one
        // instruction a kept register would have spent on `mov`. Any other use
        // (an arithmetic operand, a call argument) needs the value in a
        // register of its own first, and that is the instruction keeping saves.
        var copy_only_use: [MAX_VREGS]bool = undefined;
        @memset(used_in_loop[0..nv], false);
        @memset(used_as_call_arg[0..nv], false);
        @memset(copy_only_use[0..nv], true);

        for (0..ir_fn.block_count) |bi| {
            const blk = &ir_fn.blocks[bi];
            const in_loop = block_in_loop[bi];
            for (0..blk.inst_count) |ii| {
                const inst = blk.insts[ii];
                if (in_loop) {
                    if (inst.src1 > 0 and inst.src1 < MAX_VREGS) used_in_loop[inst.src1] = true;
                    if (inst.src2 > 0 and inst.src2 < MAX_VREGS) used_in_loop[inst.src2] = true;
                }
                if (inst.op == .call) {
                    for (0..@min(inst.arg_count, inst.args.len)) |ai| {
                        const a = inst.args[ai];
                        if (a > 0 and a < MAX_VREGS) used_as_call_arg[a] = true;
                    }
                }
                if (inst.src1 > 0 and inst.src1 < MAX_VREGS) {
                    use_cnt[inst.src1] = use_cnt[inst.src1] +| 1;
                    if (inst.op != .copy) copy_only_use[inst.src1] = false;
                    if (inst.op != .ret and !(isCommutative(inst.op) and self.vreg_const_known[inst.src1] and fitsI32NonMin(self.vreg_const_imm[inst.src1]))) {
                        non_foldable[inst.src1] = true;
                    }
                }
                if (inst.src2 > 0 and inst.src2 < MAX_VREGS) {
                    use_cnt[inst.src2] = use_cnt[inst.src2] +| 1;
                    copy_only_use[inst.src2] = false;
                    if (self.vreg_const_known[inst.src2]) {
                        const imm = self.vreg_const_imm[inst.src2];
                        const ok = (isFoldableRhsBinOp(inst.op) and fitsI32NonMin(imm)) or
                            (isShiftOp(inst.op) and imm >= 0 and imm < 64);
                        if (!ok) non_foldable[inst.src2] = true;
                    }
                }
                for (0..@min(inst.arg_count, inst.args.len)) |ai| {
                    const a = inst.args[ai];
                    if (a > 0 and a < MAX_VREGS) {
                        use_cnt[a] = use_cnt[a] +| 1;
                        copy_only_use[a] = false;
                        if (inst.op != .call) non_foldable[a] = true;
                    }
                }
            }
        }

        // A constant that does not fit in a sign-extended imm32 is materialised
        // with a 10-byte `movabs` at every use. Folding it into an instruction
        // is therefore impossible, and when the use sits inside a loop the
        // `movabs` is re-issued on every iteration: the FNV prime in a hash
        // loop alone costs 10 bytes of I-cache and a full decode per round.
        //
        // Such a constant is instead given a register of its own (the
        // allocator below keeps it live across the whole function, so the
        // `movabs` is hoisted to the entry block) whenever the value is reused
        // or used inside a loop. A single use outside every loop still folds /
        // re-materialises, because writing it to a register once is not cheaper
        // than using it once.
        const kReuseThreshold = 2;
        for (1..nv) |v| {
            if (!self.vreg_const_known[v]) continue;
            const foldable = fitsI32NonMin(self.vreg_const_imm[v]);
            // Cheap to elide: imm32 folds straight into the using instruction,
            // and a single use pays for at most one `movabs` -- as long as that
            // one use is not inside a loop. "One static use" inside a loop body
            // means one `movabs` per iteration, which for a wide literal is
            // real per-iteration work and ten bytes of hot code.
            //
            // A single use that is only a copy is cheap inside a loop too. The
            // k-means `best_d` seed is `v240 = copy v90` in the per-point
            // preheader: keeping i64::MAX in a register emitted `mov %r12,%rdi`
            // per point, eliding it emits `movabs $0x7fff...,%rdi` per point -
            // the same one instruction - but keeping also held a callee-saved
            // register for the whole function. The centroid loop runs inside
            // that function with four array bases and a loop-carried point value
            // competing for the same five registers, and it lost: the inner loop
            // paid a spill, a reload and a store per centroid to park a literal
            // that was never read there.
            const single_use_is_cheap = use_cnt[v] <= 1 and
                (!(used_in_loop[v] and !used_as_call_arg[v]) or copy_only_use[v]);
            if (foldable or !non_foldable[v] or single_use_is_cheap) {
                self.vreg_elided_const[v] = true;
                continue;
            }
            // A value earns a register when it is reused at least twice, or
            // when it is used inside a loop and is not a call argument (inside a
            // loop each use costs one `movabs` per iteration, so even a single
            // static use pays off).
            const loop_hot = used_in_loop[v] and !used_as_call_arg[v];
            if (use_cnt[v] >= kReuseThreshold or loop_hot) {
                // Keep a register for it: it is re-materialised per use
                // otherwise, and each use is a 10-byte movabs.
                self.vreg_keep_const_reg[v] = true;
                keep_const_vregs[keep_n] = @intCast(v);
                keep_n += 1;
            }
        }
        // A function can define the same wide literal more than once (the
        // unroller copies constant definitions into each body, and separate
        // expressions may spell the same literal). One register can serve all
        // of them: they are the same bits. Collapsing duplicates keeps the
        // register budget for distinct values.
        var di: usize = 0;
        while (di < keep_n) : (di += 1) {
            const dv = keep_const_vregs[di];
            const dimm = self.vreg_const_imm[dv];
            var dj: usize = di + 1;
            while (dj < keep_n) {
                const ov = keep_const_vregs[dj];
                if (self.vreg_const_imm[ov] == dimm) {
                    self.vreg_keep_const_reg[ov] = false;
                    self.vreg_keep_const_dup[ov] = dv;
                    keep_const_vregs[dj] = keep_const_vregs[keep_n - 1];
                    keep_n -= 1;
                } else {
                    dj += 1;
                }
            }
        }

        // Most-used constants first: they save the most `movabs` bytes.
        var ki: usize = 1;
        while (ki < keep_n) : (ki += 1) {
            const key = keep_const_vregs[ki];
            const key_uses = use_cnt[key];
            var kj: usize = ki;
            while (kj > 0 and use_cnt[keep_const_vregs[kj - 1]] < key_uses) : (kj -= 1) {
                keep_const_vregs[kj] = keep_const_vregs[kj - 1];
            }
            keep_const_vregs[kj] = key;
        }
        // The allocator reads only the prefix described by this count.
        @memcpy(self.pending_keep_const_vregs[0..keep_n], keep_const_vregs[0..keep_n]);
        self.pending_keep_const_count = keep_n;
    }

    /// Constant divisors whose division sits inside a loop are compiled to a
    /// `movabs` of the magic multiplier plus `imul rcx`. Inside a loop that
    /// `movabs` is re-issued every iteration, so a handful of hot divisions can
    /// spend most of the loop body on materialising multipliers.
    ///
    /// The multipliers are therefore hoisted: each distinct one gets a
    /// callee-saved register, materialised once in the prologue. The registers
    /// are handed out here, before the vreg allocator runs, so it simply never
    /// sees them as free; they are saved/restored like any other callee-saved
    /// register the allocator would have used.
    fn analyzeParkedMagic(self: *IRCodegen, ir_fn: *const IRFn, peak_live: u32, kept_constants: usize) void {
        self.cur_magic_count = 0;
        self.cur_extra_callee_count = 0;
        for (&self.cur_magic_regs) |*r| r.* = NO_REG;
        for (&self.cur_extra_callee) |*r| r.* = NO_REG;

        var block_in_loop: [ir_mod.MAX_BLOCKS_PER_FN]bool = undefined;
        @memset(block_in_loop[0..ir_fn.block_count], false);
        for (0..ir_fn.block_count) |bi| {
            const blk = &ir_fn.blocks[bi];
            if (blk.inst_count == 0) continue;
            const term = blk.insts[blk.inst_count - 1];
            var back: [2]u16 = .{ 0xFFFF, 0xFFFF };
            if (term.op == .jump and term.target_block <= bi) back[0] = term.target_block;
            if (term.op == .cond_jump) {
                if (term.target_block <= bi) back[0] = term.target_block;
                if (term.alt_block <= bi) back[1] = term.alt_block;
            }
            for (back) |bt| {
                if (bt == 0xFFFF or bt >= ir_fn.block_count) continue;
                var lb: u32 = bt;
                while (lb <= bi) : (lb += 1) block_in_loop[lb] = true;
            }
        }

        var cand_imm: [4]i64 = .{ 0, 0, 0, 0 };
        var cand_shift: [4]u8 = .{ 0, 0, 0, 0 };
        var cand_uses: [4]u16 = .{ 0, 0, 0, 0 };
        var cand_n: usize = 0;
        for (0..ir_fn.block_count) |bi| {
            if (!block_in_loop[bi]) continue;
            const blk = &ir_fn.blocks[bi];
            for (0..blk.inst_count) |ii| {
                const inst = blk.insts[ii];
                if (inst.op != .div and inst.op != .mod) continue;
                const dv = inst.src2;
                if (dv == 0 or dv >= MAX_VREGS) continue;
                if (!self.vreg_const_known[dv]) continue;
                const imm = self.vreg_const_imm[dv];
                if (imm <= 1) continue;
                const magic = signedDivMagic(imm);
                var found = false;
                for (cand_imm[0..cand_n], 0..) |ci, ck| {
                    if (ci == magic.multiplier and cand_shift[ck] == magic.shift) {
                        found = true;
                        break;
                    }
                }
                if (found) continue;
                if (cand_n == cand_imm.len) continue;
                cand_imm[cand_n] = magic.multiplier;
                cand_shift[cand_n] = magic.shift;
                cand_uses[cand_n] = 0;
                cand_n += 1;
            }
        }
        if (cand_n == 0) return;

        // How many times each candidate is actually needed, so that when there
        // are more candidates than spare registers the hottest ones win.
        for (0..ir_fn.block_count) |bi| {
            if (!block_in_loop[bi]) continue;
            const blk = &ir_fn.blocks[bi];
            for (0..blk.inst_count) |ii| {
                const inst = blk.insts[ii];
                if (inst.op != .div and inst.op != .mod) continue;
                const dv = inst.src2;
                if (dv == 0 or dv >= MAX_VREGS) continue;
                if (!self.vreg_const_known[dv]) continue;
                const imm = self.vreg_const_imm[dv];
                if (imm <= 1) continue;
                const mg = signedDivMagic(imm);
                for (cand_imm[0..cand_n], 0..) |ci, k| {
                    if (ci == mg.multiplier and cand_shift[k] == mg.shift) cand_uses[k] +|= 1;
                }
            }
        }
        // Insertion sort, most-needed first.
        var a: usize = 1;
        while (a < cand_n) : (a += 1) {
            const ki = cand_imm[a];
            const ku = cand_uses[a];
            const ks = cand_shift[a];
            var b: usize = a;
            while (b > 0 and cand_uses[b - 1] < ku) : (b -= 1) {
                cand_imm[b] = cand_imm[b - 1];
                cand_uses[b] = cand_uses[b - 1];
                cand_shift[b] = cand_shift[b - 1];
            }
            cand_imm[b] = ki;
            cand_uses[b] = ku;
            cand_shift[b] = ks;
        }

        // Budget: never reserve a register the allocator actually needs. Each
        // parked multiplier removes one register from the pool for the whole
        // function, so it can only be afforded while the peak live-vreg count
        // stays below the pool size.
        // `peak_live` already counts the kept constants, which hold permanent
        // registers. What matters for parking is the pressure from the *other*
        // live values: those are the ones a callee-saved register would have to
        // serve if it were not parked.
        var peak_no_consts: u32 = 0;
        {
            var live_delta: [MAX_VREGS + 2]i32 = @splat(0);
            const span = @min(@as(usize, peak_live) + 2, MAX_VREGS);
            _ = span;
            var max_pos: u32 = 0;
            for (1..@min(@as(usize, ir_fn.vreg_count) + 2, MAX_VREGS)) |lv| {
                if (self.vreg_elided_const[lv] or self.vreg_keep_const_reg[lv]) continue;
                if (self.vreg_start[lv] > self.vreg_end[lv]) continue;
                const ls: usize = @min(self.vreg_start[lv], @as(u32, @intCast(MAX_VREGS - 1)));
                const le: usize = @min(self.vreg_end[lv] + 1, @as(u32, @intCast(MAX_VREGS - 1)));
                live_delta[ls] += 1;
                live_delta[le] -= 1;
                max_pos = @max(max_pos, self.vreg_end[lv]);
            }
            var run: i32 = 0;
            const stop = @min(@as(usize, max_pos) + 2, MAX_VREGS);
            for (0..stop) |lp| {
                run += live_delta[lp];
                if (run > 0 and @as(u32, @intCast(run)) > peak_no_consts) peak_no_consts = @intCast(run);
            }
        }
        // One callee-saved register is kept back as headroom, and the kept
        // constants are already out of the pool.
        const capacity: u32 = ALL_ALLOC_REGS.len;
        if (peak_no_consts + 1 >= capacity) return;
        const room_all: usize = @intCast(capacity - peak_no_consts - 1);
        const callee_free: usize = if (kept_constants + 1 >= CALLEE_SAVED_POOL.len)
            0
        else
            CALLEE_SAVED_POOL.len - kept_constants - 1;
        const room = @min(room_all, callee_free);
        if (cand_n > room) cand_n = room;
        for (0..cand_n) |k| {
            self.cur_magic_vals[k] = cand_imm[k];
            self.cur_magic_shifts[k] = cand_shift[k];
            self.cur_extra_callee[k] = CALLEE_SAVED_POOL[CALLEE_SAVED_POOL.len - 1 - k];
            self.cur_extra_callee_count += 1;
        }
        self.cur_magic_count = cand_n;
    }

    /// Hand back the callee-saved register whose current owner dies soonest,
    /// evicting it to a spill slot. Used only for values that must live in a
    /// callee-saved register.
    fn stealCalleeReg(self: *IRCodegen, reg_owner: *[16]u16, used_callee_mask: *u16, next_spill: *u32) u8 {
        _ = used_callee_mask;
        var best_r: u8 = NO_REG;
        var best_end: u32 = std.math.maxInt(u32);
        for (CALLEE_SAVED_POOL) |r| {
            if (self.isParkedMagicReg(r)) continue;
            const own = reg_owner[r];
            if (own == 0) continue;
            // Never evict a kept wide constant: its register is what allows the
            // prologue to define it at all, so eviction would leave the value
            // undefined instead of merely slower.
            if (self.vreg_keep_const_reg[own]) continue;
            if (self.vreg_end[own] < best_end) {
                best_end = self.vreg_end[own];
                best_r = r;
            }
        }
        if (best_r == NO_REG) return NO_REG;
        const evicted = reg_owner[best_r];
        self.vreg_reg[evicted] = NO_REG;
        self.vreg_spill_slot[evicted] = self.cur_total_locals + next_spill.*;
        next_spill.* += 1;
        reg_owner[best_r] = 0;
        return best_r;
    }

    /// True when `r` was taken out of the allocator pool by
    /// `analyzeParkedMagic` for this function.
    fn isParkedMagicReg(self: *const IRCodegen, r: u8) bool {
        for (self.cur_extra_callee[0..self.cur_extra_callee_count]) |mr| {
            if (mr == r) return true;
        }
        return false;
    }

    fn isCommutative(op: IROp) bool {
        return switch (op) {
            .add, .mul, .bit_and, .bit_or, .bit_xor, .cmp_eq, .cmp_ne => true,
            else => false,
        };
    }

    // ═══════════════════════════════════════════════════════════
    // Addressing-mode fold
    // ═══════════════════════════════════════════════════════════
    //
    // `buf[i]` and `@read_u64(@ptr_add(base, i * 8))` both ask for an address
    // made from a base plus a scaled offset. x86 computes
    // `[base + index*scale + disp]` inside the memory operand itself, so with
    // the fold the pointer and (when unused elsewhere) the scaled offset never
    // exist: vregs leave the allocator's problem, and the access avoids a shift
    // plus add and any spill/reload traffic those temporaries would require.
    //
    // The decision is taken once, in planAddrFolds, before live ranges are
    // measured. The emitter reads the same table, so planning and emission can
    // never disagree about whether an instruction exists; a disagreement would
    // read a vreg the allocator was told to skip.

    const FusedXor32 = struct {
        shift_op: IROp,
        product: u16,
        shift: u16,
        partial: u16,
        index_step: u16,
        index_base: u16,
        index_imm: i32,
        result: u16,
        skip_count: u8,
    };

    /// Match the native-friendly chain `product >> 32`, XOR that with product,
    /// add a nearby loop index, and XOR again. The four IR instructions can be
    /// emitted as `lea index+imm, tmp; xor product,tmp; sar/shr product,32;
    /// xor tmp,product`, avoiding a copy of product for the shift.
    fn matchFusedXor32(self: *const IRCodegen, blk: *const IRBlock, ii: usize) ?FusedXor32 {
        if (ii + 2 >= blk.inst_count) return null;
        const shift = blk.insts[ii];
        const partial = blk.insts[ii + 1];
        var index_pos = ii + 2;
        // The unroller often materializes the small addend immediately before
        // its use. It is safe to jump over that definition only when ordinary
        // codegen would elide it and rematerialize at any other use.
        while (index_pos < blk.inst_count) : (index_pos += 1) {
            const between = blk.insts[index_pos];
            if (between.op != .const_int) break;
            if (between.dest == 0 or between.dest >= MAX_VREGS or !self.vreg_elided_const[between.dest]) return null;
        }
        if (index_pos + 1 >= blk.inst_count or index_pos - ii > 253) return null;
        const index = blk.insts[index_pos];
        const result = blk.insts[index_pos + 1];
        if ((shift.op != .shr and shift.op != .ushr) or shift.dest == 0 or shift.dest >= MAX_VREGS or
            shift.src1 == 0 or shift.src1 >= MAX_VREGS or shift.src2 == 0 or shift.src2 >= MAX_VREGS or
            !self.vreg_const_known[shift.src2] or self.vreg_const_imm[shift.src2] != 32)
        {
            return null;
        }
        if (partial.op != .bit_xor or partial.dest == 0 or partial.dest >= MAX_VREGS or
            !((partial.src1 == shift.src1 and partial.src2 == shift.dest) or
                (partial.src2 == shift.src1 and partial.src1 == shift.dest)))
        {
            return null;
        }
        if (index.op != .add or index.dest == 0 or index.dest >= MAX_VREGS or
            result.op != .bit_xor or result.dest == 0 or result.dest >= MAX_VREGS or
            !((result.src1 == partial.dest and result.src2 == index.dest) or
                (result.src2 == partial.dest and result.src1 == index.dest)))
        {
            return null;
        }

        const lhs_const = index.src1 > 0 and index.src1 < MAX_VREGS and self.vreg_const_known[index.src1];
        const rhs_const = index.src2 > 0 and index.src2 < MAX_VREGS and self.vreg_const_known[index.src2];
        if (lhs_const == rhs_const) return null;
        const base = if (lhs_const) index.src2 else index.src1;
        const imm_v = if (lhs_const) index.src1 else index.src2;
        if (base == 0 or base >= MAX_VREGS or base == shift.dest or base == partial.dest or
            base == index.dest or base == result.dest or self.vreg_elided_const[base] or self.vreg_fold_away[base])
        {
            return null;
        }
        const imm = self.vreg_const_imm[imm_v];
        if (imm < std.math.minInt(i32) or imm > std.math.maxInt(i32)) return null;
        return .{
            .shift_op = shift.op,
            .product = shift.src1,
            .shift = shift.dest,
            .partial = partial.dest,
            .index_step = index.dest,
            .index_base = base,
            .index_imm = @intCast(imm),
            .result = result.dest,
            .skip_count = @intCast(index_pos - ii + 2),
        };
    }

    fn emitFusedXor32(self: *IRCodegen, fusion: FusedXor32) void {
        var taken: u16 = 0;
        const product_reg: u8 = if (self.vregPhys(fusion.product)) |r|
            r
        else blk: {
            const r = self.pickScratchReg(taken);
            self.loadVregToReg(fusion.product, r);
            break :blk r;
        };
        taken |= @as(u16, 1) << @intCast(product_reg);

        const index_reg: u8 = if (fusion.index_base == fusion.product)
            product_reg
        else if (self.vregPhys(fusion.index_base)) |r|
            r
        else blk: {
            const r = self.pickScratchReg(taken);
            self.loadVregToReg(fusion.index_base, r);
            break :blk r;
        };
        taken |= @as(u16, 1) << @intCast(index_reg);

        const temp_reg = self.pickScratchReg(taken);
        self.emitLeaRegDisp(temp_reg, index_reg, fusion.index_imm);
        self.emitBinRegReg(.bit_xor, temp_reg, product_reg);
        const subop: u8 = if (fusion.shift_op == .shr) 7 else 5;
        self.emit8(if (product_reg >= 8) 0x49 else 0x48);
        self.emit8(0xC1);
        self.emit8(0xC0 | (subop << 3) | (product_reg & 7));
        self.emit8(32);
        self.emitBinRegReg(.bit_xor, product_reg, temp_reg);
        self.storeRegToVreg(product_reg, fusion.result);
    }

    /// How often each vreg is read anywhere in the function.
    fn countVregUses(ir_fn: *const IRFn, out: *[MAX_VREGS]u16) void {
        const n: usize = @min(@as(usize, ir_fn.vreg_count) + 2, MAX_VREGS);
        @memset(out[0..n], 0);
        for (0..ir_fn.block_count) |bi| {
            const blk = &ir_fn.blocks[bi];
            for (0..blk.inst_count) |ii| {
                const inst = blk.insts[ii];
                if (inst.src1 > 0 and inst.src1 < MAX_VREGS) out[inst.src1] +|= 1;
                if (inst.src2 > 0 and inst.src2 < MAX_VREGS) out[inst.src2] +|= 1;
                for (0..@min(inst.arg_count, inst.args.len)) |ai| {
                    if (inst.args[ai] > 0 and inst.args[ai] < MAX_VREGS) out[inst.args[ai]] +|= 1;
                }
            }
        }
    }

    /// The one definition of `v`, when it sits in block `bi` strictly before
    /// instruction `before`. Same-block-only keeps the folded access reading
    /// exactly the value the unfolded one would have read.
    fn singleDefBefore(self: *const IRCodegen, ir_fn: *const IRFn, v: u16, bi: usize, before: usize) ?IRInst {
        if (v == 0 or v >= MAX_VREGS) return null;
        if (self.vreg_def_cnt[v] != 1) return null;
        for (0..ir_fn.block_count) |ob| {
            const blk = &ir_fn.blocks[ob];
            for (0..blk.inst_count) |oi| {
                if (blk.insts[oi].dest != v) continue;
                if (ob != bi or oi >= before) return null;
                return blk.insts[oi];
            }
        }
        return null;
    }

    /// The index of the instruction in `blk` that defines `v` strictly before
    /// `before`, or null if there is none. Only used for vregs whose single
    /// definition singleDefBefore has already established.
    fn defIndexOf(blk: *const IRBlock, v: u16, before: usize) ?usize {
        if (v == 0) return null;
        for (0..@min(before, blk.inst_count)) |oi| {
            if (blk.insts[oi].dest == v) return oi;
        }
        return null;
    }

    /// rotateLoops moves the induction-variable step to the top of the body, so
    /// between the pointer-add instruction and the memory access that folds it
    /// the offset register can already have moved on:
    ///
    ///     addr = sieve + q            // wants q (or @ptr_add(sieve, q))
    ///     q = q + 1                   // the register now holds q+1
    ///     count += *addr              // folds against the register => q+1
    ///
    /// Folding naively there reads one element late, which is both a wrong
    /// answer and a read one past the span the bounds-hoist guard proved.
    ///
    /// Only one shape can be compensated. When the window redefines the offset
    /// itself as `idx = idx + c`, the register the access reads holds idx+c no
    /// matter how the allocator placed it, and the wanted address
    /// `[base + (idx_new - c)*scale]` is `[base + idx_new*scale - c*scale]`, so
    /// the displacement absorbs the drift exactly.
    ///
    /// An instruction that merely *reads* the offset needs no reaction here,
    /// however tempting it looks. Out of SSA the step usually arrives as
    ///
    ///     addr = a + q        // or addr = @ptr_add(a, q)
    ///     t = q + 1          // a different vreg, dead at the copy below
    ///     v = *addr
    ///     q = t
    ///
    /// and since `t` is a two-address add of `q` with no later reader of `q`,
    /// the allocator would like to run it in place on q's own register - which
    /// would leave the access reading q+1. What stops it is not this scan but
    /// instReadsVregFolded: the folded access counts as a reader of the offset
    /// at its own position, so the in-place alias is refused and `t` gets a
    /// register of its own. Live ranges cover the rest, because the offset
    /// stays live to the access. Refusing the fold here as well would only
    /// throw away the win: measured on a 64-bit accumulate-and-step loop, it
    /// cost both of the loop's folded accesses and left the shift and the add
    /// standing. The base, which nothing else guards, is never allowed to move.
    ///
    /// Returns the displacement correction to add, or null to refuse the fold.
    fn foldWindowAdjust(self: *const IRCodegen, blk: *const IRBlock, from: usize, to: usize, base: u16, idx: u16, scale: u8) ?i32 {
        var drift: i64 = 0;
        var ii = from + 1;
        while (ii < to) : (ii += 1) {
            const inst = blk.insts[ii];
            const d = inst.dest;
            if (d == base) return null;
            if (idx == 0) continue;
            if (d != idx) continue;
            // The offset itself is redefined here, so the register the access
            // reads holds the new value; only a constant step can be undone.
            if (inst.op != .add) return null;
            const a = inst.src1;
            const b = inst.src2;
            if (a == idx and b > 0 and b < MAX_VREGS and self.vreg_const_known[b]) {
                drift += @as(i64, @bitCast(self.vreg_const_imm[b]));
            } else if (b == idx and a > 0 and a < MAX_VREGS and self.vreg_const_known[a]) {
                drift += @as(i64, @bitCast(self.vreg_const_imm[a]));
            } else return null;
        }
        if (drift == 0) return 0;
        const scaled: i64 = drift << @intCast(scale);
        const back: i64 = -scaled;
        if (back < std.math.minInt(i32) or back > std.math.maxInt(i32)) return null;
        return @intCast(back);
    }

    /// Decide every addressing-mode fold in this function.
    fn planAddrFolds(self: *IRCodegen, ir_fn: *const IRFn, fused: *[MAX_VREGS]bool) void {
        const n: usize = @min(@as(usize, ir_fn.vreg_count) + 2, MAX_VREGS);
        @memset(self.vreg_fold_base[0..n], 0);
        @memset(self.vreg_fold_idx[0..n], 0);
        @memset(self.vreg_fold_scale[0..n], 0);
        @memset(self.vreg_fold_disp[0..n], 0);
        @memset(self.vreg_fold_away[0..n], false);
        @memset(self.vreg_fold_byte[0..n], false);
        var use_cnt: [MAX_VREGS]u16 = @splat(0);
        countVregUses(ir_fn, &use_cnt);
        // Uses of an offset expression that a fold consumed. When that reaches the
        // total, the shift or multiply itself is dead and goes too.
        var folded_off_uses: [MAX_VREGS]u16 = @splat(0);
        @memset(folded_off_uses[0..n], 0);

        for (0..ir_fn.block_count) |bi| {
            const blk = &ir_fn.blocks[bi];
            for (0..blk.inst_count) |ii| {
                const acc = blk.insts[ii];
                // The 64-bit builtin and ordinary dereference forms, plus the
                // byte builtins. Each has a native addressing mode to fold into;
                // a byte load with an index is `movzbl disp(base,index,scale)`.
                // The u32 builtins stay out: they need a separate encoding and
                // nothing in the corpus currently uses them.
                const is_byte: bool = switch (acc.op) {
                    .call_read_byte, .call_write_byte => true,
                    .call_read_u64, .call_write_u64, .deref_load, .deref_store => false,
                    else => continue,
                };
                if ((acc.op == .call_read_byte or acc.op == .call_write_byte or
                    acc.op == .call_read_u64 or acc.op == .call_write_u64) and acc.arg_count < 1) continue;
                if ((acc.op == .call_write_u64 or acc.op == .call_write_byte) and acc.arg_count < 2) continue;
                if ((acc.op == .call_write_u64 or acc.op == .call_write_byte or acc.op == .deref_store) and
                    foldedAccessValue(acc) == 0) continue;
                const addr = foldedAccessAddress(acc);
                if (addr == 0 or addr >= MAX_VREGS) continue;
                // One reader only. Anything else still needs the pointer as a
                // value, so it has to be materialised regardless.
                if (use_cnt[addr] != 1) continue;
                const pa = self.singleDefBefore(ir_fn, addr, bi, ii) orelse continue;
                const base: u16 = switch (pa.op) {
                    .call_ptr_add => if (pa.arg_count >= 2) pa.args[0] else continue,
                    .add => pa.src1,
                    else => continue,
                };
                const off: u16 = switch (pa.op) {
                    .call_ptr_add => pa.args[1],
                    .add => pa.src2,
                    else => unreachable,
                };
                if (base == 0 or base >= MAX_VREGS) continue;
                if (off == 0 or off >= MAX_VREGS) continue;
                if (base == off) continue; // SIB wants two distinct registers

                var idx: u16 = off;
                var scale: u8 = 0;
                var disp: i32 = 0;
                var consumed_off = false;
                if (off < MAX_VREGS and self.vreg_const_known[off]) {
                    // A byte access folded onto a constant offset would need a
                    // base+disp byte encoding for no real gain (the pointer is
                    // loop-invariant anyway), so leave that shape unfolded.
                    if (is_byte) continue;
                    // A constant offset is a displacement, not an index.
                    const cv = self.vreg_const_imm[off];
                    if (!fitsI32NonMin(cv)) continue;
                    idx = 0;
                    disp = @intCast(cv);
                } else if (self.singleDefBefore(ir_fn, off, bi, ii)) |sd| {
                    // `i << s` and `i * 2^s` are the scale field of the addressing
                    // mode; x86 multiplies for free, so the shift stops existing.
                    var sh: u8 = 0;
                    var src: u16 = 0;
                    if (sd.op == .shl and sd.src2 > 0 and sd.src2 < MAX_VREGS and
                        self.vreg_const_known[sd.src2] and self.vreg_const_imm[sd.src2] >= 1 and
                        self.vreg_const_imm[sd.src2] <= 3)
                    {
                        sh = @intCast(self.vreg_const_imm[sd.src2]);
                        src = sd.src1;
                    } else if (sd.op == .mul) {
                        const s1c = sd.src1 > 0 and sd.src1 < MAX_VREGS and self.vreg_const_known[sd.src1];
                        const s2c = sd.src2 > 0 and sd.src2 < MAX_VREGS and self.vreg_const_known[sd.src2];
                        if (s1c != s2c) {
                            const cv = if (s1c) self.vreg_const_imm[sd.src1] else self.vreg_const_imm[sd.src2];
                            const lg: ?u8 = switch (cv) {
                                2 => 1,
                                4 => 2,
                                8 => 3,
                                else => null,
                            };
                            if (lg) |l| {
                                sh = l;
                                src = if (s1c) sd.src2 else sd.src1;
                            }
                        }
                    }
                    if (src > 0 and src < MAX_VREGS and src != base) {
                        idx = src;
                        scale = sh;
                        // Not recorded yet: the window check below can still
                        // refuse this fold. Only count the offset after the
                        // address expression itself is definitely folded; an
                        // unfolded `add`/`call_ptr_add` still needs its value.
                        consumed_off = true;
                    }
                }

                // The fold reads base and idx at the *access*, not where the
                // pointer expression sat. Walk the window in between: refuse if
                // the base moved or the offset moved by anything but a constant
                // step, and otherwise let the displacement absorb that step.
                const pa_ii = defIndexOf(blk, addr, ii) orelse continue;
                var win = pa_ii;
                if (idx != 0 and idx != off) {
                    // The index is the pre-shift value, read by the shift that
                    // defined `off`, which sits at or before the address add.
                    if (defIndexOf(blk, off, ii)) |sd_ii| win = @min(win, sd_ii);
                }
                const adj = self.foldWindowAdjust(blk, win, ii, base, idx, scale) orelse continue;
                const disp_sum: i64 = @as(i64, disp) + @as(i64, adj);
                if (disp_sum < std.math.minInt(i32) or disp_sum > std.math.maxInt(i32)) continue;
                disp = @intCast(disp_sum);
                if (consumed_off) folded_off_uses[off] +|= 1;

                self.vreg_fold_base[addr] = base;
                self.vreg_fold_idx[addr] = idx;
                self.vreg_fold_scale[addr] = scale;
                self.vreg_fold_disp[addr] = disp;
                self.vreg_fold_byte[addr] = is_byte;
                self.vreg_fold_away[addr] = true;
                fused[addr] = true;
            }
        }

        // Second sweep: an offset expression every one of whose readers was folded
        // away is dead. Dropping it returns a register to the values a hot loop
        // actually needs, which is the point of the fold.
        for (0..ir_fn.block_count) |bi| {
            const blk = &ir_fn.blocks[bi];
            for (0..blk.inst_count) |ii| {
                const inst = blk.insts[ii];
                const d = inst.dest;
                if (d == 0 or d >= MAX_VREGS) continue;
                if (inst.op != .shl and inst.op != .mul) continue;
                if (folded_off_uses[d] == 0 or folded_off_uses[d] != use_cnt[d]) continue;
                fused[d] = true;
                self.vreg_fold_away[d] = true;
            }
        }
    }

    /// A scratch register for the fold. rax and r11 are never handed to a vreg,
    /// rcx and rdx only by the div/mod hardware preference, so this always finds
    /// one; the second pass exists only so a fold can never fail halfway through
    /// emitting, after planning already removed the instructions it replaces.
    fn pickScratchReg(self: *const IRCodegen, taken: u16) u8 {
        for ([_]u8{ 0, 1, 2, 11 }) |r| {
            if ((taken & (@as(u16, 1) << @intCast(r))) != 0) continue;
            if (self.reg_is_allocated[r]) continue;
            if (self.isParkedMagicReg(r)) continue;
            return r;
        }
        for ([_]u8{ 0, 1, 2, 11 }) |r| {
            if ((taken & (@as(u16, 1) << @intCast(r))) != 0) continue;
            return r;
        }
        return 0;
    }

    /// The register an address operand reads from: its own when the allocator gave
    /// it one, otherwise a scratch loaded with it.
    fn foldOperandReg(self: *IRCodegen, v: u16, taken: *u16) u8 {
        if (v < MAX_VREGS) {
            if (self.vregPhys(v)) |r| return r;
        }
        const s = self.pickScratchReg(taken.*);
        self.loadVregToReg(v, s);
        taken.* |= @as(u16, 1) << @intCast(s);
        return s;
    }

    /// Emit an access whose address planAddrFolds folded, at the width the plan
    /// recorded (64-bit or byte). Returns false when this access is not folded,
    /// so the caller runs its ordinary path.
    fn emitFoldedMemAccess(self: *IRCodegen, inst: IRInst, is_write: bool) bool {
        const addr = foldedAccessAddress(inst);
        if (addr == 0 or addr >= MAX_VREGS) return false;
        const base_v = self.vreg_fold_base[addr];
        if (base_v == 0) return false;
        const val_v = if (is_write) foldedAccessValue(inst) else 0;
        if (is_write and val_v == 0) return false;
        const idx_v = self.vreg_fold_idx[addr];
        const scale: u2 = @intCast(self.vreg_fold_scale[addr]);
        const disp = self.vreg_fold_disp[addr];
        const is_byte = self.vreg_fold_byte[addr];

        var taken: u16 = 0;
        const base_reg = self.foldOperandReg(base_v, &taken);
        // rsp is not in any allocator pool and not in the scratch list, so it
        // can never come back as an index; emitMemLoadIdxScaleDisp asserts the
        // same invariant the unfolded paths already rely on.
        // NO_REG, not 0, marks "this access has no index register". rax is
        // register 0 and it is the first scratch pickScratchReg offers, so an
        // index that has to be reloaded from a spill slot arrives here *as* 0.
        // Testing the register for 0 instead of the vreg silently dropped the
        // index and emitted `mov (%base)` for `base[idx]` - a wrong element and
        // no trap, because the address is still inside its chunk. The checked
        // path below never had this bug: it branches on `idx_v`, not on the
        // register.
        const idx_reg: u8 = if (idx_v != 0) self.foldOperandReg(idx_v, &taken) else NO_REG;

        var mem_base = base_reg;
        var mem_idx: u8 = idx_reg; // NO_REG when the access has no index
        var mem_scale: u2 = scale;
        var mem_disp = disp;
        if (!inst.unchecked_access) {
            // The probe wants the address in a register, so one `lea` stands in
            // for the shift, the add and any spill traffic around them. base and
            // idx are dead once it is computed, which frees their scratches for
            // the value a store still has to load.
            const probe = self.pickScratchReg(taken);
            if (idx_v == 0) {
                self.emitLeaRegDisp(probe, base_reg, disp);
            } else {
                self.emitLeaRegIdxScaleDisp(probe, base_reg, idx_reg, scale, disp);
            }
            self.emitPtrTrapN(probe, if (is_byte) 1 else 8);
            mem_base = probe;
            mem_idx = NO_REG;
            mem_scale = 0;
            mem_disp = 0;
            taken = @as(u16, 1) << @intCast(probe);
        }

        if (!is_write) {
            const dst_reg: u8 = self.vregPhys(inst.dest) orelse self.pickScratchReg(taken);
            if (is_byte) {
                if (mem_idx == NO_REG) {
                    self.emitMemLoadByte(dst_reg, mem_base);
                } else {
                    self.emitMemLoadByteIdxScaleDisp(dst_reg, mem_base, mem_idx, mem_scale, mem_disp);
                }
            } else if (mem_idx == NO_REG) {
                self.emitMemLoadDisp(dst_reg, mem_base, mem_disp);
            } else {
                self.emitMemLoadIdxScaleDisp(dst_reg, mem_base, mem_idx, mem_scale, mem_disp);
            }
            if (inst.dest != 0 and self.vregPhys(inst.dest) == null) self.storeRegToVreg(dst_reg, inst.dest);
            return true;
        }

        // A byte store of a constant needs no register for the value at all:
        // `movb $imm8, disp(base,index,scale)` is one instruction. Buffer
        // clearing - the marking loops of 03_sieve - is exactly this shape.
        if (is_byte and val_v > 0 and val_v < MAX_VREGS and self.vreg_const_known[val_v]) {
            const imm8: u8 = @truncate(@as(u64, @bitCast(self.vreg_const_imm[val_v])));
            if (mem_idx == NO_REG) {
                self.emitMemStoreByteImm(mem_base, imm8);
            } else {
                self.emitMemStoreByteImmIdxScaleDisp(mem_base, mem_idx, mem_scale, mem_disp, imm8);
            }
        } else {
            // A cached f64 whose last use is this store can go straight from its
            // SSE register to memory (one movq-to-memory instead of the GPR round
            // trip). fpPublish skipped the home write-through for these vregs, so
            // the home is not current — but it is never read again. Only the 8-byte
            // form qualifies; a byte store never carries an f64 value.
            if (!is_byte and val_v > 0 and val_v < MAX_VREGS and
                self.fp_store_last_use[val_v] and self.fp_xmm[val_v] != NO_XMM)
            {
                const xc = self.fp_xmm[val_v];
                if (mem_idx == NO_REG) {
                    self.emitMemStoreXmmDisp(xc, mem_base, mem_disp);
                } else {
                    self.emitMemStoreXmmIdxScaleDisp(xc, mem_base, mem_idx, mem_scale, mem_disp);
                }
                // Keep the mapping: a second store of the same value still
                // needs the SSE register (its GPR home was never published).
            } else {
                var val_reg: u8 = NO_REG;
                if (val_v > 0 and val_v < MAX_VREGS) val_reg = self.vregPhys(val_v) orelse NO_REG;
                if (val_reg == NO_REG) {
                    val_reg = self.pickScratchReg(taken);
                    taken |= @as(u16, 1) << @intCast(val_reg);
                    self.loadVregToReg(val_v, val_reg);
                }
                if (is_byte) {
                    if (mem_idx == NO_REG) {
                        self.emitMemStoreByte(mem_base, val_reg);
                    } else {
                        self.emitMemStoreByteIdxScaleDisp(mem_base, mem_idx, mem_scale, mem_disp, val_reg);
                    }
                } else if (mem_idx == NO_REG) {
                    self.emitMemStoreDisp(mem_base, val_reg, mem_disp);
                } else {
                    self.emitMemStoreIdxScaleDisp(mem_base, mem_idx, mem_scale, mem_disp, val_reg);
                }
            }
        }
        if (inst.dest != 0) {
            if (self.vregPhys(inst.dest)) |dr| {
                self.xorReg(dr, dr);
            } else {
                const z = self.pickScratchReg(taken);
                self.xorReg(z, z);
                self.storeRegToVreg(z, inst.dest);
            }
        }
        return true;
    }
    fn allocRegsForFn(self: *IRCodegen, ir_fn: *const IRFn) void {
        // Reset only the live vreg range. Every one of these arrays is indexed by
        // a vreg belonging to the function currently being compiled (<= vreg_count),
        // and the scans below only ever look at those entries, so clearing all
        // MAX_VREGS (4096) slots per function was pure overhead: ~9 KB of stores
        // for each of the module's functions, twice-filled arrays included.
        const n_vregs: usize = @min(@as(usize, ir_fn.vreg_count) + 2, MAX_VREGS);
        @memset(self.vreg_reg[0..n_vregs], NO_REG);
        @memset(self.vreg_spill_slot[0..n_vregs], 0);
        @memset(self.vreg_last_use[0..n_vregs], 0);
        @memset(self.vreg_start[0..n_vregs], 0xFFFF_FFFF);
        @memset(self.vreg_end[0..n_vregs], 0);
        @memset(self.vreg_crosses_call[0..n_vregs], false);
        @memset(self.vreg_copy_hint[0..n_vregs], 0);
        @memset(self.vreg_abs_alias[0..n_vregs], 0);
        @memset(self.vreg_pref_hw_reg[0..n_vregs], NO_REG);
        @memset(self.vreg_fused_xor_start[0..n_vregs], false);
        @memset(self.vreg_fused_xor_product[0..n_vregs], 0);

        self.pending_keep_const_count = 0;
        self.analyzeElidedConsts(ir_fn);
        // analyzeElidedConsts decides which wide constants deserve a register;
        // snapshot that list here, once per function, so later passes cannot
        // leave a stale list pointing into another function's vreg space.
        const keep_n = self.pending_keep_const_count;
        for (0..keep_n) |k| self.cur_keep_const_vregs[k] = self.pending_keep_const_vregs[k];
        self.cur_keep_const_count = keep_n;

        var block_start_pos: [ir_mod.MAX_BLOCKS_PER_FN]u32 = @splat(0);
        var block_end_pos: [ir_mod.MAX_BLOCKS_PER_FN]u32 = @splat(0);
        var call_positions: [1024]u32 = undefined;
        var call_pos_count: usize = 0;
        var overflow_call_min_pos: u32 = std.math.maxInt(u32);

        var max_vreg: u32 = 0;
        var pos: u32 = 0;
        var vreg_weight: [MAX_VREGS]u32 = @splat(0);
        var vreg_fused_skip: [MAX_VREGS]bool = @splat(false);
        // Use counts for fusions that suppress an intermediate vreg's live
        // range. The emitter may only omit that value when the matched pattern
        // accounts for every use: otherwise the fallback emits the original
        // instructions but the allocator has already discarded their value.
        var vreg_use_cnt: [MAX_VREGS]u16 = undefined;
        countVregUses(ir_fn, &vreg_use_cnt);

        // `t = x OP c` immediately followed by `x = copy t` is what destructSSA
        // leaves behind for an in-place update: SSA names the new value `t`
        // because `x` may only be defined once per path, and the copy then puts
        // it back. On the machine that is `lea 0x1(%r8),%r10; mov %r10,%r8` -
        // two instructions and a whole register for a value that is dead the
        // moment it is copied. The live-range model cannot see the sharing on
        // its own: `x` is read before the update in the same loop body, so the
        // back-edge pass stretches its range over the whole loop and it
        // overlaps `t`'s. Recording the alias here and resolving it once every
        // register is handed out is what lets the copy disappear.
        var in_place_alias: [MAX_VREGS]u16 = @splat(0);
        var in_place_use_cnt: [MAX_VREGS]u16 = undefined;
        countVregUses(ir_fn, &in_place_use_cnt);

        // Absolute-value candidates, keyed by the select's destination: the
        // vreg holding `x` and the position of the `neg`. Whether the alias is
        // taken is decided after every live range is final, because it depends
        // on `x` dying exactly at the select.
        var abs_cand_x: [MAX_VREGS]u16 = @splat(0);
        var abs_cand_pos: [MAX_VREGS]u32 = @splat(0);

        // Decided before any live range is measured: a folded pointer and its
        // scaled offset are not values any more, so they must not compete for
        // a register or extend one.
        self.planAddrFolds(ir_fn, &vreg_fused_skip);

        for (0..ir_fn.block_count) |bi| {
            block_start_pos[bi] = pos;
            const blk = &ir_fn.blocks[bi];
            for (0..blk.inst_count) |ii| {
                const inst = blk.insts[ii];
                if (self.matchFusedXor32(blk, ii)) |fusion| {
                    const usable = vreg_use_cnt[fusion.product] == 2 and
                        vreg_use_cnt[fusion.shift] == 1 and
                        vreg_use_cnt[fusion.partial] == 1 and
                        vreg_use_cnt[fusion.index_step] == 1 and
                        self.vreg_def_cnt[fusion.product] == 1 and
                        self.vreg_def_cnt[fusion.shift] == 1 and
                        self.vreg_def_cnt[fusion.partial] == 1 and
                        self.vreg_def_cnt[fusion.index_step] == 1 and
                        self.vreg_def_cnt[fusion.result] == 1 and
                        !self.vreg_elided_const[fusion.product] and
                        !self.vreg_elided_const[fusion.result] and
                        !vreg_fused_skip[fusion.product] and
                        !vreg_fused_skip[fusion.shift] and
                        !vreg_fused_skip[fusion.partial] and
                        !vreg_fused_skip[fusion.index_step] and
                        !vreg_fused_skip[fusion.result] and
                        !vreg_fused_skip[fusion.index_base] and
                        in_place_alias[fusion.result] == 0 and
                        self.vreg_fused_xor_product[fusion.result] == 0;
                    if (usable) {
                        var product_root = fusion.product;
                        var alias_hops: usize = 0;
                        while (product_root < MAX_VREGS and in_place_alias[product_root] != 0 and alias_hops < MAX_VREGS) : (alias_hops += 1) {
                            product_root = in_place_alias[product_root];
                        }
                        if (product_root != 0 and product_root < MAX_VREGS and alias_hops < MAX_VREGS) {
                            vreg_fused_skip[fusion.shift] = true;
                            vreg_fused_skip[fusion.partial] = true;
                            vreg_fused_skip[fusion.index_step] = true;
                            self.vreg_fused_xor_start[fusion.shift] = true;
                            self.vreg_fused_xor_product[fusion.result] = product_root;
                            in_place_alias[fusion.result] = product_root;

                            // If the fused result feeds a multiply immediately, the
                            // x86 two-address multiply can overwrite the same product
                            // register too. This removes the multiply's input-to-
                            // destination copy between unrolled hash steps.
                            const mul_pos = ii + fusion.skip_count;
                            if (mul_pos < blk.inst_count) {
                                const mul = blk.insts[mul_pos];
                                if (mul.op == .mul and mul.dest > 0 and mul.dest < MAX_VREGS and
                                    (mul.src1 == fusion.result or mul.src2 == fusion.result) and
                                    vreg_use_cnt[fusion.result] == 1 and self.vreg_def_cnt[mul.dest] == 1 and
                                    mul.dest != product_root and !self.vreg_elided_const[mul.dest] and
                                    !vreg_fused_skip[mul.dest] and in_place_alias[mul.dest] == 0 and
                                    self.vreg_fused_xor_product[mul.dest] == 0)
                                {
                                    in_place_alias[mul.dest] = product_root;
                                    self.vreg_fused_xor_product[mul.dest] = product_root;
                                }
                            }
                        }
                    }
                }
                if (inst.op == .copy and inst.dest > 0 and inst.dest < MAX_VREGS and
                    inst.src1 > 0 and inst.src1 < MAX_VREGS and !self.vreg_elided_const[inst.src1])
                {
                    if (self.vreg_copy_hint[inst.dest] == 0) self.vreg_copy_hint[inst.dest] = inst.src1;
                    if (self.vreg_copy_hint[inst.src1] == 0) self.vreg_copy_hint[inst.src1] = inst.dest;
                } else if (inst.dest > 0 and inst.dest < MAX_VREGS) {
                    const two_addr_s1: u16 = switch (inst.op) {
                        .add, .sub, .mul, .bit_and, .bit_or, .bit_xor, .shl, .shr, .ushr => inst.src1,
                        .mod => if (inst.src2 > 0 and inst.src2 < MAX_VREGS and self.vreg_const_known[inst.src2]) inst.src1 else 0,
                        .call_ptr_add => if (inst.arg_count >= 1) inst.args[0] else 0,
                        else => 0,
                    };
                    if (two_addr_s1 > 0 and two_addr_s1 < MAX_VREGS and !self.vreg_elided_const[two_addr_s1]) {
                        if (self.vreg_copy_hint[inst.dest] == 0) self.vreg_copy_hint[inst.dest] = two_addr_s1;
                    }
                    // The temporary may only be read by the copy that writes the
                    // operand back, or sharing the operand's register would
                    // overwrite a value some later instruction still needs.
                    if (two_addr_s1 > 0 and two_addr_s1 < MAX_VREGS and
                        two_addr_s1 != inst.dest and in_place_use_cnt[inst.dest] == 1 and
                        !self.vreg_elided_const[inst.dest] and !self.vreg_keep_const_reg[inst.dest] and
                        !vreg_fused_skip[inst.dest] and !vreg_fused_skip[two_addr_s1] and
                        ii + 1 < blk.inst_count)
                    {
                        // The write-back copy does not have to be the very next
                        // instruction. `destructSSA` groups a loop body's updates
                        // and then their copies, so `acc = acc + x` arrives as
                        // three defs followed by three copies:
                        //
                        //     [9]  v13 = add v51, v12       [13] v51 = copy v13
                        //     [11] v17 = add v52, v16       [14] v52 = copy v17
                        //     [12] v20 = add v53, v19       [15] v53 = copy v20
                        //
                        // An adjacent-only match left every one of those a
                        // `lea`/`mov` pair where the source says `add`; in
                        // 08_bitmix that was five of the hot loop's twenty-seven
                        // instructions. Sharing the operand's register across the
                        // gap is still sound. The copy is in the same block, so
                        // no branch can skip it, and the scan below refuses the
                        // alias the moment anything reads the operand, writes the
                        // operand, or redefines the temporary before the copy
                        // runs - which is also what keeps `t = add a, 1; a =
                        // copy b; b = copy t` shapes out of it. Those reads go
                        // through `instReadsVregFolded`, not `instReadsVreg`:
                        // an access whose address was folded reads its base and
                        // index at the access site and names neither in its
                        // args, and 02_nbody's accumulation loop has exactly
                        // that in the gap. Liveness here is
                        // interval-based and the operand is used at both ends of
                        // the gap, so its interval already spans every position
                        // in between and no other vreg can be handed the
                        // register mid-gap.
                        var q: usize = ii + 1;
                        while (q < blk.inst_count) : (q += 1) {
                            const nq = blk.insts[q];
                            if (nq.op == .copy and nq.dest == two_addr_s1 and nq.src1 == inst.dest) {
                                if (in_place_alias[inst.dest] == 0) in_place_alias[inst.dest] = two_addr_s1;
                                break;
                            }
                            if (nq.dest == two_addr_s1 or nq.dest == inst.dest) break;
                            if (self.instReadsVregFolded(nq, two_addr_s1)) break;
                        }
                    }
                }
                // `t = neg x ; c = cmp_gt x, t ; r = select c ? x : t` is how
                // `@max(d, 0 - d)` reaches codegen. `neg` already leaves the
                // sign of -x in the flags, so one `cmovg` replaces the compare
                // and the two moves that feed the select - but only if the
                // result lands in the register `x` already occupies, which has
                // to be arranged here, while the positions are known.
                if (inst.op == .neg and ii + 2 < blk.inst_count and
                    inst.src1 > 0 and inst.src1 < MAX_VREGS and
                    inst.dest > 0 and inst.dest < MAX_VREGS and
                    self.vreg_def_cnt[inst.dest] == 1 and self.vreg_def_cnt[inst.src1] == 1 and
                    !self.vreg_elided_const[inst.src1])
                {
                    const ac = blk.insts[ii + 1];
                    const as = blk.insts[ii + 2];
                    if (ac.op == .cmp_gt and ac.src1 == inst.src1 and ac.src2 == inst.dest and
                        ac.dest > 0 and ac.dest < MAX_VREGS and self.vreg_def_cnt[ac.dest] == 1 and
                        as.op == .select and as.src1 == ac.dest and as.src2 == inst.src1 and
                        as.dest > 0 and as.dest < MAX_VREGS and as.dest != inst.src1 and
                        as.arg_count > 0 and as.args[0] == inst.dest and
                        !self.vreg_elided_const[as.dest] and !self.vreg_keep_const_reg[as.dest])
                    {
                        abs_cand_x[as.dest] = inst.src1;
                        abs_cand_pos[as.dest] = pos;
                    }
                }
                // An FP comparison is admitted here only for the one consumer
                // the emitter actually fuses, `.cond_jump`. Marking a bool that
                // the emitter goes on to materialise anyway leaves it with no
                // register and no home to be stored to, which is how the first
                // version of this condition - copied from the integer case,
                // where `.select` is fused too - corrupted the value. The
                // single-use scan below is what makes this agree with the
                // emitter's own `vreg_last_use[dest] == pos + 1` test.
                const fp_branch_fuse = isFpBranchFusable(inst.op) and blk.insts[ii + 1].op == .cond_jump;
                if (ii + 1 < blk.inst_count and (isCmpOp(inst.op) or fp_branch_fuse) and (blk.insts[ii + 1].op == .cond_jump or blk.insts[ii + 1].op == .select) and
                    inst.dest > 0 and inst.dest < MAX_VREGS and blk.insts[ii + 1].src1 == inst.dest and
                    self.vreg_def_cnt[inst.dest] == 1)
                {
                    // Verify no other instruction uses inst.dest (only the immediately following cond_jump or select)
                    var single_next_use = true;
                    for (0..ir_fn.block_count) |obi| {
                        const ob = &ir_fn.blocks[obi];
                        for (0..ob.inst_count) |oii| {
                            if (obi == bi and oii == ii + 1) continue;
                            const oi = ob.insts[oii];
                            if (oi.src1 == inst.dest or oi.src2 == inst.dest) {
                                single_next_use = false;
                                break;
                            }
                            for (0..@min(oi.arg_count, oi.args.len)) |ai| {
                                if (oi.args[ai] == inst.dest) {
                                    single_next_use = false;
                                    break;
                                }
                            }
                            if (!single_next_use) break;
                        }
                        if (!single_next_use) break;
                    }
                    if (single_next_use) vreg_fused_skip[inst.dest] = true;
                }
                if (ii + 2 < blk.inst_count and inst.op == .bit_and and
                    (blk.insts[ii + 1].op == .cmp_eq or blk.insts[ii + 1].op == .cmp_ne) and
                    (blk.insts[ii + 2].op == .cond_jump or blk.insts[ii + 2].op == .select) and
                    inst.dest > 0 and inst.dest < MAX_VREGS and
                    blk.insts[ii + 1].src1 == inst.dest and
                    self.vreg_def_cnt[inst.dest] == 1 and
                    blk.insts[ii + 1].dest > 0 and blk.insts[ii + 1].dest < MAX_VREGS and
                    blk.insts[ii + 2].src1 == blk.insts[ii + 1].dest and
                    self.vreg_def_cnt[blk.insts[ii + 1].dest] == 1)
                {
                    const next_i = blk.insts[ii + 1];
                    const is_c2 = next_i.src2 > 0 and next_i.src2 < MAX_VREGS and self.vreg_const_known[next_i.src2];
                    if (is_c2 and self.vreg_const_imm[next_i.src2] == 0) {
                        const is_mc = inst.src2 > 0 and inst.src2 < MAX_VREGS and self.vreg_const_known[inst.src2];
                        // The emitter's bit_and + compare + branch/select
                        // fusion replaces both intermediate values only when
                        // each has exactly one reader. In particular, the
                        // masked value may also feed an arm after the branch;
                        // in that case emission falls back to the original
                        // instructions and both vregs must remain allocated.
                        if (is_mc and fitsI32NonMin(self.vreg_const_imm[inst.src2]) and
                            vreg_use_cnt[inst.dest] == 1 and vreg_use_cnt[next_i.dest] == 1)
                        {
                            vreg_fused_skip[inst.dest] = true;
                            vreg_fused_skip[next_i.dest] = true;
                        }
                    }
                }
                if (ii + 1 < blk.inst_count and inst.op == .mul and blk.insts[ii + 1].op == .add and
                    inst.dest > 0 and inst.dest < MAX_VREGS and
                    (blk.insts[ii + 1].src1 == inst.dest or blk.insts[ii + 1].src2 == inst.dest) and
                    self.vreg_def_cnt[inst.dest] == 1)
                {
                    const next_i = blk.insts[ii + 1];
                    const is_mc = inst.src2 > 0 and inst.src2 < MAX_VREGS and self.vreg_const_known[inst.src2];
                    const other_v = if (next_i.src1 == inst.dest) next_i.src2 else next_i.src1;
                    const is_ac = other_v > 0 and other_v < MAX_VREGS and self.vreg_const_known[other_v];
                    if (is_mc and is_ac) {
                        const mval = self.vreg_const_imm[inst.src2];
                        if (mval == 3 or mval == 5 or mval == 9) {
                            // Suppressing the multiply's live range is only sound
                            // when the fused lea is actually emitted. The emitter
                            // (compileIRInst, "Fused mul(3,5,9) + add imm") fuses
                            // only when the add is the multiply's LAST use - it
                            // additionally requires next.dest == mul.dest or
                            // vreg_last_use[mul.dest] == cur_pos + 1. If anything
                            // else also reads the multiply (an overflow/bounds
                            // guard `add v11, big` is the common case), that guard
                            // fails, the emitter falls back to a separate mul+add,
                            // and a suppressed live range leaves the multiply with
                            // no register: the lea parks the product in a scratch
                            // register that is then dead, while every consumer
                            // reads the never-initialised home as zero. This is a
                            // silent miscompile (see
                            // ai/noema_v3/native_addr_miscompile_repro.lir:
                            // offs[5 + 3*k] collapses to offs[5] every iteration).
                            // Requiring a single use makes the skip fire exactly
                            // when the fusion does: with use_cnt == 1 the add is
                            // the only reader, so vreg_last_use[mul.dest] is the
                            // add's position (cur_pos + 1) and the emitter fuses.
                            if (fitsI32NonMin(self.vreg_const_imm[other_v]) and vreg_use_cnt[inst.dest] == 1) {
                                vreg_fused_skip[inst.dest] = true;
                            }
                        }
                    }
                }
                if (inst.src1 > 0 and inst.src1 < MAX_VREGS and !self.vreg_elided_const[inst.src1]) {
                    const v = inst.src1;
                    max_vreg = @max(max_vreg, v);
                    self.vreg_last_use[v] = pos;
                    if (!vreg_fused_skip[v]) {
                        self.vreg_start[v] = @min(self.vreg_start[v], pos);
                        self.vreg_end[v] = @max(self.vreg_end[v], pos);
                        vreg_weight[v] +|= 1;
                    }
                }
                if (inst.src2 > 0 and inst.src2 < MAX_VREGS and !self.vreg_elided_const[inst.src2]) {
                    const v = inst.src2;
                    max_vreg = @max(max_vreg, v);
                    self.vreg_last_use[v] = pos;
                    if (!vreg_fused_skip[v]) {
                        self.vreg_start[v] = @min(self.vreg_start[v], pos);
                        self.vreg_end[v] = @max(self.vreg_end[v], pos);
                        vreg_weight[v] +|= 1;
                    }
                }
                for (0..@min(inst.arg_count, inst.args.len)) |ai| {
                    const v = inst.args[ai];
                    if (v > 0 and v < MAX_VREGS and !self.vreg_elided_const[v]) {
                        max_vreg = @max(max_vreg, v);
                        self.vreg_last_use[v] = pos;
                        if (!vreg_fused_skip[v]) {
                            self.vreg_start[v] = @min(self.vreg_start[v], pos);
                            self.vreg_end[v] = @max(self.vreg_end[v], pos);
                            vreg_weight[v] +|= 1;
                        }
                    }
                }
                if (inst.dest > 0 and inst.dest < MAX_VREGS and !self.vreg_elided_const[inst.dest]) {
                    const v = inst.dest;
                    max_vreg = @max(max_vreg, v);
                    if (!vreg_fused_skip[v]) {
                        self.vreg_start[v] = @min(self.vreg_start[v], pos);
                        self.vreg_end[v] = @max(self.vreg_end[v], pos);
                        vreg_weight[v] +|= 1;
                    }
                }
                if (isCallClobberingOp(inst.op)) {
                    if (call_pos_count < call_positions.len) {
                        call_positions[call_pos_count] = pos;
                        call_pos_count += 1;
                    } else if (pos < overflow_call_min_pos) {
                        overflow_call_min_pos = pos;
                    }
                }
                // A folded access reads its base and its index *here*, not
                // where the pointer-add instruction it replaced sat. The two
                // can be separated by real work - `cen[q] = s / m` computes the
                // quotient between building the pointer and using it - and a
                // live range that ends at the pointer would let the allocator
                // hand that register to the instruction in between. Extending
                // both operands to the access is what keeps the folded form
                // reading the values it was planned against.
                // Deliberately keyed on the fold table, not on an op list: the
                // emitter folds whatever planAddrFolds marked, so the live
                // ranges have to cover exactly that set and no less.
                const fa = foldedAccessAddress(inst);
                if (fa > 0 and fa < MAX_VREGS and self.vreg_fold_base[fa] != 0) {
                    const fold_ops = [2]u16{ self.vreg_fold_base[fa], self.vreg_fold_idx[fa] };
                    for (fold_ops) |fv| {
                        if (fv == 0 or fv >= MAX_VREGS or self.vreg_elided_const[fv]) continue;
                        max_vreg = @max(max_vreg, @as(u32, fv));
                        self.vreg_last_use[fv] = pos;
                        if (!vreg_fused_skip[fv]) {
                            self.vreg_start[fv] = @min(self.vreg_start[fv], pos);
                            self.vreg_end[fv] = @max(self.vreg_end[fv], pos);
                            vreg_weight[fv] +|= 1;
                        }
                    }
                }
                pos += 1;
            }
            block_end_pos[bi] = if (pos > block_start_pos[bi]) pos - 1 else pos;
        }

        // Extend live ranges across loop back-edges and weight loop-hot variables
        for (0..ir_fn.block_count) |bi| {
            const blk = &ir_fn.blocks[bi];
            if (blk.inst_count == 0) continue;
            const term = blk.insts[blk.inst_count - 1];
            var back_targets: [2]u16 = .{ 0xFFFF, 0xFFFF };
            if (term.op == .jump and term.target_block <= bi) back_targets[0] = term.target_block;
            if (term.op == .cond_jump) {
                if (term.target_block <= bi) back_targets[0] = term.target_block;
                if (term.alt_block <= bi) back_targets[1] = term.alt_block;
            }
            for (back_targets) |bt| {
                if (bt == 0xFFFF) continue;
                const loop_start = block_start_pos[bt];
                const loop_end = block_end_pos[bi];
                for (bt..bi + 1) |lbi| {
                    const lb = &ir_fn.blocks[lbi];
                    for (0..lb.inst_count) |lii| {
                        const linst = lb.insts[lii];
                        if (linst.src1 > 0 and linst.src1 < MAX_VREGS) vreg_weight[linst.src1] +|= 8;
                        if (linst.src2 > 0 and linst.src2 < MAX_VREGS) vreg_weight[linst.src2] +|= 8;
                        for (0..@min(linst.arg_count, linst.args.len)) |lai| {
                            const la = linst.args[lai];
                            if (la > 0 and la < MAX_VREGS) vreg_weight[la] +|= 8;
                        }
                        if (linst.dest > 0 and linst.dest < MAX_VREGS) vreg_weight[linst.dest] +|= 8;
                    }
                }
                var v: u32 = 1;
                while (v <= max_vreg) : (v += 1) {
                    if (self.vreg_start[v] < loop_start and self.vreg_end[v] >= loop_start) {
                        self.vreg_end[v] = @max(self.vreg_end[v], loop_end);
                    } else if (self.vreg_def_cnt[v] > 1 and self.vreg_start[v] <= loop_end and self.vreg_end[v] >= loop_start) {
                        var read_before_def = false;
                        for (bt..bi + 1) |chk_lbi| {
                            const chk_lb = &ir_fn.blocks[chk_lbi];
                            var found_def = false;
                            for (0..chk_lb.inst_count) |chk_lii| {
                                const linst = chk_lb.insts[chk_lii];
                                if (instReadsVreg(linst, @intCast(v))) {
                                    read_before_def = true;
                                    break;
                                }
                                if (linst.dest == v) {
                                    found_def = true;
                                    break;
                                }
                            }
                            if (read_before_def or found_def) break;
                        }
                        if (read_before_def or self.vreg_end[v] > loop_end) {
                            self.vreg_end[v] = @max(self.vreg_end[v], loop_end);
                            if (self.vreg_start[v] > loop_start) {
                                self.vreg_start[v] = loop_start;
                            }
                        }
                    }
                }
            }
        }

        // A fused result occupies the product's physical register from the
        // product definition through every use of the final XOR result. Merge
        // those intervals after loop extension, so no intervening vreg is
        // assigned to the register that emission will mutate in place.
        for (1..@min(@as(usize, max_vreg) + 1, MAX_VREGS)) |rv| {
            const product = self.vreg_fused_xor_product[rv];
            if (product == 0 or product >= MAX_VREGS) continue;
            if (self.vreg_start[rv] > self.vreg_end[rv] or self.vreg_start[product] > self.vreg_end[product]) continue;
            self.vreg_start[product] = @min(self.vreg_start[product], self.vreg_start[rv]);
            self.vreg_end[product] = @max(self.vreg_end[product], self.vreg_end[rv]);
            vreg_weight[product] +|= vreg_weight[rv];
        }

        // Apply the absolute-value aliases now that every range is final. `x`
        // must die at the select - the fused form writes the result over it -
        // and its range then becomes the pair's range, so one register covers
        // both and nothing else can be handed it in between.
        var abs_alias: [MAX_VREGS]u16 = @splat(0);
        for (1..@min(@as(usize, max_vreg) + 1, MAX_VREGS)) |rv| {
            const xv = abs_cand_x[rv];
            if (xv == 0 or xv >= MAX_VREGS) continue;
            if (self.vreg_last_use[xv] != abs_cand_pos[rv] + 2) continue;
            if (self.vreg_start[xv] > self.vreg_end[xv]) continue;
            if (self.vreg_start[rv] > self.vreg_end[rv]) continue;
            self.vreg_start[xv] = @min(self.vreg_start[xv], self.vreg_start[rv]);
            self.vreg_end[xv] = @max(self.vreg_end[xv], self.vreg_end[rv]);
            vreg_weight[xv] +|= vreg_weight[rv];
            abs_alias[rv] = @intCast(xv);
            self.vreg_abs_alias[rv] = @intCast(xv);
        }

        // These checked vector builtins emit internal helper calls while the
        // instruction is being lowered, then reload their operands for the
        // actual SIMD loop. Keep their arguments out of caller-saved registers
        // even though the IR-level last use is the call instruction itself.
        // Without this implicit-call edge, a non-inlined vectorized loop can
        // reload a clobbered pointer after the bounds-check helper returns.
        for (0..ir_fn.block_count) |bi| {
            const blk = &ir_fn.blocks[bi];
            for (0..blk.inst_count) |ii| {
                const inst = blk.insts[ii];
                if (inst.op != .call_vec_axpy and inst.op != .call_vec_dot and inst.op != .call_vec_exp_sum) continue;
                for (inst.args[0..@min(inst.arg_count, inst.args.len)]) |arg| {
                    // Mark every arg as crossing the call, even elided consts.
                    // An elided const materialised into a GPR has that register
                    // clobbered by the call; if its live range extends past the
                    // call (e.g. to a later store), the mapping must be
                    // invalidated so the next read reloads from the spill slot.
                    if (arg > 0 and arg < MAX_VREGS) {
                        self.vreg_crosses_call[arg] = true;
                    }
                }
            }
        }

        var order: [MAX_VREGS]u16 = undefined;
        var order_count: usize = 0;
        var v: u32 = 1;
        while (v <= max_vreg) : (v += 1) {
            if (self.vreg_elided_const[v] or vreg_fused_skip[v] or self.vreg_start[v] > self.vreg_end[v]) continue;
            // An in-place alias takes its operand's register once every register
            // is decided; asking for one of its own in the meantime only holds a
            // register it is about to give back, and holding it can be what
            // pushes a real value out.
            if (in_place_alias[v] != 0 or abs_alias[v] != 0) continue;
            for (call_positions[0..call_pos_count]) |cp| {
                // A result defined by this call is live after the call, not
                // across it. Its start position equals cp; only values already
                // live before the call can be clobbered by it.
                if (self.vreg_start[v] < cp and cp < self.vreg_end[v]) {
                    self.vreg_crosses_call[v] = true;
                    break;
                }
            }
            if (!self.vreg_crosses_call[v] and self.vreg_end[v] > overflow_call_min_pos) {
                self.vreg_crosses_call[v] = true;
            }
            order[order_count] = @intCast(v);
            order_count += 1;
        }

        // Also compute vreg_crosses_call for elided consts. They are skipped in
        // the allocation order, but their GPR homes can still be clobbered by a
        // call that occurs between their definition and a later use (e.g. a
        // store). If the elision status changes at codegen time, the vreg
        // becomes a regular vreg with a stale GPR mapping after the call.
        for (1..max_vreg + 1) |ev| {
            if (!self.vreg_elided_const[ev]) continue;
            if (self.vreg_start[ev] > self.vreg_end[ev]) continue;
            for (call_positions[0..call_pos_count]) |cp| {
                if (self.vreg_start[ev] <= cp and cp < self.vreg_end[ev]) {
                    self.vreg_crosses_call[ev] = true;
                    break;
                }
            }
        }

        // Record preferred hardware registers for arguments of calls and hardware div/mod
        for (0..ir_fn.block_count) |bi| {
            const blk = &ir_fn.blocks[bi];
            for (0..blk.inst_count) |ii| {
                const inst = blk.insts[ii];
                if (inst.op == .call) {
                    // The ABI already returns a scalar in RAX. If its sole use
                    // is the next commutative add into the other operand, keep
                    // it there and consume it directly instead of copying it to
                    // an allocator register. The adjacency and unique-definition
                    // checks ensure no generated instruction can clobber RAX in
                    // between.
                    if (inst.dest > 0 and inst.dest < MAX_VREGS and ii + 1 < blk.inst_count and
                        self.vreg_def_cnt[inst.dest] == 1 and !self.vreg_elided_const[inst.dest] and
                        self.vreg_pref_hw_reg[inst.dest] == NO_REG and self.vreg_copy_hint[inst.dest] == 0)
                    {
                        const call_pos = block_start_pos[bi] + @as(u32, @intCast(ii));
                        const next = blk.insts[ii + 1];
                        if (next.op == .add and self.vreg_start[inst.dest] == call_pos and
                            self.vreg_last_use[inst.dest] == call_pos + 1)
                        {
                            const other = if (next.src1 == inst.dest) next.src2 else if (next.src2 == inst.dest) next.src1 else 0;
                            if (other > 0 and other < MAX_VREGS and other != inst.dest and next.dest == other) {
                                self.vreg_pref_hw_reg[inst.dest] = 0;
                            }
                        }
                    }

                    for (0..@min(inst.arg_count, ARG_REGS.len)) |ai| {
                        const av = inst.args[ai];
                        if (av > 0 and av < MAX_VREGS and !self.vreg_crosses_call[av]) {
                            const hw = ARG_REGS[ai];
                            if (hw == 7 or hw == 6 or hw == 8 or hw == 9) {
                                if (self.vreg_pref_hw_reg[av] == NO_REG) {
                                    self.vreg_pref_hw_reg[av] = hw;
                                }
                            }
                        }
                    }
                }
                // No hardware preference is recorded for div/mod operands. x86-64
                // needs the dividend in rax:rdx but takes the divisor from *any*
                // general register, and the emitter below already moves the divisor
                // into rcx at the point of use, so homing it in rcx (or the remainder
                // in rdx) saved at most one mov per operation. What it cost was far
                // more: rcx and rdx are the emitter's reserved scratch registers
                // (see ALL_ALLOC_REGS / the scratch note above), and dozens of
                // emission paths write them unconditionally. A vreg homed in one of
                // them was therefore silently overwritten anywhere else in the
                // function - a divisor of `x % d` became 0 after an unrelated
                // inlined zero-fill wrote its constant through rcx, which traps on
                // the division-by-zero check instead of computing the remainder.
                // Keeping rcx/rdx out of the allocator's hands makes that whole
                // class impossible rather than patching each scratch site.
            }
        }

        // Live ranges are known now, so the peak number of simultaneously live
        // vregs can be measured. Two budgets below read it: how many registers a
        // parked magic multiplier may take, and how many wide constants may be
        // promised one. It has to be measured *before* those constants stretch
        // their own ranges over the whole function, or the stretch hides the
        // pressure the program itself already has.
        var peak_live: u32 = 0;
        {
            var live_delta: [MAX_VREGS + 2]i32 = @splat(0);
            const span = @min(@as(usize, pos) + 2, MAX_VREGS);
            for (1..@min(@as(usize, max_vreg) + 1, MAX_VREGS)) |lv| {
                if (self.vreg_elided_const[lv] or vreg_fused_skip[lv]) continue;
                if (self.vreg_start[lv] > self.vreg_end[lv]) continue;
                const ls: usize = @min(self.vreg_start[lv], @as(u32, @intCast(MAX_VREGS - 1)));
                const le: usize = @min(self.vreg_end[lv] + 1, @as(u32, @intCast(MAX_VREGS - 1)));
                live_delta[ls] += 1;
                live_delta[le] -= 1;
            }
            var run: i32 = 0;
            for (0..span) |lp| {
                run += live_delta[lp];
                if (run > 0 and @as(u32, @intCast(run)) > peak_live) peak_live = @intCast(run);
            }
        }

        // Wider-than-imm32 constants that are reused many times keep a register:
        // force their live range over the whole function so the allocator both
        // assigns one and never evicts them (eviction would re-issue the
        // `movabs` inside the loop, which is the cost this avoids).
        //
        // A register can only be promised while callee-saved ones are left. The
        // allocator hands out caller-saved registers first for values that do
        // not cross a call, but a kept constant must survive the whole function,
        // so it can only live in the five callee-saved registers. Keeping more
        // constants than that was a correctness bug: the extras received no
        // register, yet both the prologue materialisation and the defining
        // `const_int` instruction skipped them, so every later read saw whatever
        // happened to be in the register the allocator reused.
        //
        // Function entry holds no live values, so the count of live values at
        // position zero plus the kept constants is a safe upper bound on the
        // callee-saved pressure.
        var live_at_entry: u32 = 0;
        for (1..@min(@as(usize, max_vreg) + 1, MAX_VREGS)) |lv| {
            if (self.vreg_elided_const[lv] or vreg_fused_skip[lv]) continue;
            if (self.vreg_start[lv] > self.vreg_end[lv]) continue;
            if (self.vreg_start[lv] == 0) live_at_entry += 1;
        }
        const callee_room: usize = if (live_at_entry + 1 >= CALLEE_SAVED_POOL.len)
            0
        else
            @as(usize, CALLEE_SAVED_POOL.len - 1 - live_at_entry);
        // ... and only while the function has a register to spare. A kept
        // constant is live from entry to return, so it is live at the peak too:
        // promising one when the program already needs more registers than exist
        // does not remove a `movabs`, it decides *who* gets spilled instead -
        // and the greedy pass spills whatever is cheapest by weight, which in a
        // nested loop is the value the inner loop reads every iteration.
        // k-means peaks at 14 live vregs against 10 allocatable registers; the
        // golden-ratio literal it kept in rbx is read once per point, while the
        // centroid loop it starved reloaded a spilled value once per centroid.
        const pressure_room: usize = if (peak_live >= ALL_ALLOC_REGS.len)
            0
        else
            ALL_ALLOC_REGS.len - peak_live;
        const kept_room: usize = @min(callee_room, pressure_room);
        // The list is ordered most-used first; keep as many as the register
        // budget allows. A constant that is not kept is fully elided-or-plain
        // (see below), so a partial selection stays consistent: only `kept_n`
        // entries are marked, and the rest fall back to the untouched analysis.
        var kept_n: usize = 0;
        for (self.cur_keep_const_vregs[0..self.cur_keep_const_count]) |kv| {
            if (kept_n >= kept_room) break;
            self.vreg_keep_const_reg[kv] = true;
            self.vreg_start[kv] = 0;
            self.vreg_end[kv] = pos + 1;
            self.vreg_crosses_call[kv] = true;
            vreg_weight[kv] +|= 1 << 20;
            self.cur_keep_const_vregs[kept_n] = kv;
            kept_n += 1;
        }
        // Anything beyond the budget must not stay marked as kept by the
        // analysis pass, or it would be skipped by both the prologue and the
        // defining `const_int`.
        for (self.cur_keep_const_vregs[kept_n..self.cur_keep_const_count]) |kv| {
            self.vreg_keep_const_reg[kv] = false;
        }
        self.cur_keep_const_count = kept_n;

        // A duplicate has no register of its own only when its target is
        // actually kept; if the target fell outside `kept_n`, drop the
        // duplicate link so it falls back to normal allocation/materialisation.
        for (1..@min(@as(usize, max_vreg) + 1, MAX_VREGS)) |dv| {
            const dup_target = self.vreg_keep_const_dup[dv];
            if (dup_target != 0) {
                if (self.vreg_keep_const_reg[dup_target]) {
                    self.vreg_elided_const[dv] = true;
                } else {
                    self.vreg_keep_const_dup[dv] = 0;
                    self.vreg_keep_const_reg[dv] = false;
                }
            }
        }

        // Kept constants and parked magic multipliers compete for the same five
        // callee-saved registers. Budget them together: whatever the kept
        // constants left over is what parking may use, otherwise the two
        // decisions independently believe they have room for more.
        self.analyzeParkedMagic(ir_fn, peak_live, kept_n);

        var i: usize = 1;
        while (i < order_count) : (i += 1) {
            const key = order[i];
            const key_start = self.vreg_start[key];
            var j: usize = i;
            while (j > 0 and self.vreg_start[order[j - 1]] > key_start) : (j -= 1) {
                order[j] = order[j - 1];
            }
            order[j] = key;
        }

        var reg_owner: [16]u16 = @splat(0);
        var used_callee_mask: u16 = 0;
        var next_spill: u32 = 1;

        for (order[0..order_count]) |cur_v| {
            if (self.vreg_elided_const[cur_v]) continue;
            const cur_s = self.vreg_start[cur_v];

            // RAX is reserved from ordinary allocation, but an immediately
            // consumed call result may use it as its return-value home. Release
            // that short-lived assignment once its inclusive interval is past.
            const rax_owner = reg_owner[0];
            if (rax_owner != 0 and self.vreg_end[rax_owner] < cur_s) reg_owner[0] = 0;

            for (ALL_ALLOC_REGS) |r| {
                const own = reg_owner[r];
                if (own != 0 and self.vreg_end[own] < cur_s) {
                    reg_owner[r] = 0;
                }
            }

            var chosen: u8 = NO_REG;

            // A kept wide constant is live over the whole function, so it must
            // land in a callee-saved register: a caller-saved one is destroyed
            // by the first call in its range, and the prologue materialisation
            // writes it once at entry. This has to be decided before the copy
            // hint and hardware-preference paths below, which can hand out
            // caller-saved registers. Such a value is never spilled either -
            // spilling would reintroduce the `movabs` this removes, and a
            // spilled value would leave the prologue with no register to write.
            if (self.vreg_keep_const_reg[cur_v]) {
                for (CALLEE_SAVED_POOL) |r| {
                    if (reg_owner[r] == 0 and !self.isParkedMagicReg(r)) {
                        chosen = r;
                        break;
                    }
                }
                if (chosen == NO_REG) chosen = self.stealCalleeReg(&reg_owner, &used_callee_mask, &next_spill);
                if (chosen != NO_REG) {
                    reg_owner[chosen] = cur_v;
                    self.vreg_reg[cur_v] = chosen;
                    used_callee_mask |= @as(u16, 1) << @intCast(chosen);
                } else {
                    // Unreachable while the kept count is capped by the pool
                    // size. Give up the register so the defining `const_int`
                    // falls back to a plain `movabs`, keeping the value defined.
                    self.vreg_keep_const_reg[cur_v] = false;
                    self.vreg_reg[cur_v] = NO_REG;
                }
                continue;
            }

            // Check copy coalescing / dying two-address reuse hint first
            const hint_v = self.vreg_copy_hint[cur_v];
            if (hint_v > 0 and hint_v < MAX_VREGS) {
                const hr = self.vreg_reg[hint_v];
                if (hr != NO_REG) {
                    const can_take = ((reg_owner[hr] == 0) or
                        (reg_owner[hr] == hint_v and self.vreg_end[hint_v] <= cur_s)) and
                        !self.isParkedMagicReg(hr);
                    const is_callee = (hr == 3 or hr >= 12);
                    if (can_take and (!self.vreg_crosses_call[cur_v] or is_callee)) {
                        chosen = hr;
                    }
                }
            }

            // Check hardware register preference (e.g. call argument setup)
            if (chosen == NO_REG and !self.vreg_crosses_call[cur_v]) {
                const pref_hw = self.vreg_pref_hw_reg[cur_v];
                if (pref_hw != NO_REG and reg_owner[pref_hw] == 0 and !self.isParkedMagicReg(pref_hw)) {
                    chosen = pref_hw;
                }
            }

            if (chosen == NO_REG and !self.vreg_crosses_call[cur_v]) {
                for (CALLER_SAVED_POOL) |r| {
                    if (reg_owner[r] == 0) {
                        chosen = r;
                        break;
                    }
                }
            }
            if (chosen == NO_REG) {
                for (CALLEE_SAVED_POOL) |r| {
                    if (reg_owner[r] == 0 and !self.isParkedMagicReg(r)) {
                        chosen = r;
                        break;
                    }
                }
            }

            if (chosen != NO_REG) {
                reg_owner[chosen] = cur_v;
                self.vreg_reg[cur_v] = chosen;
                if (chosen == 3 or chosen >= 12) {
                    used_callee_mask |= @as(u16, 1) << @intCast(chosen);
                }
            } else {
                const pool = if (self.vreg_crosses_call[cur_v]) &CALLEE_SAVED_POOL else &ALL_ALLOC_REGS;
                var best_r: u8 = NO_REG;
                var best_weight: u32 = vreg_weight[cur_v];
                var best_end: u32 = self.vreg_end[cur_v];
                for (pool) |r| {
                    if (self.isParkedMagicReg(r)) continue;
                    const own = reg_owner[r];
                    if (own == 0) continue;
                    if (self.vreg_keep_const_reg[own]) continue;
                    const ow = vreg_weight[own];
                    const oe = self.vreg_end[own];
                    if (ow < best_weight or (ow == best_weight and oe > best_end)) {
                        best_weight = ow;
                        best_end = oe;
                        best_r = r;
                    }
                }
                if (best_r != NO_REG) {
                    const evicted = reg_owner[best_r];
                    self.vreg_reg[evicted] = NO_REG;
                    self.vreg_spill_slot[evicted] = ir_fn.total_locals + next_spill;
                    next_spill += 1;
                    reg_owner[best_r] = cur_v;
                    self.vreg_reg[cur_v] = best_r;
                    if (best_r == 3 or best_r >= 12) {
                        used_callee_mask |= @as(u16, 1) << @intCast(best_r);
                    }
                } else {
                    self.vreg_reg[cur_v] = NO_REG;
                    self.vreg_spill_slot[cur_v] = ir_fn.total_locals + next_spill;
                    next_spill += 1;
                }
            }
        }

        // Resolve the in-place aliases now that every register is decided: the
        // temporary takes the operand's register, so the arithmetic lands
        // straight in it and the copy emits nothing (`movRegReg` skips a move
        // onto itself). An alias is dropped when the operand was spilled - there
        // is no register to share - when the operand's register holds a parked
        // magic multiplier, which the update would clobber, or when the
        // temporary itself crosses a call and so needs a callee-saved register
        // of its own.
        for (1..@min(@as(usize, max_vreg) + 1, MAX_VREGS)) |av| {
            const asrc = in_place_alias[av];
            if (asrc == 0 or asrc >= MAX_VREGS) continue;
            const sr = self.vreg_reg[asrc];
            if (!self.vreg_crosses_call[av] and sr != NO_REG and !self.isParkedMagicReg(sr)) {
                self.vreg_reg[av] = sr;
            } else {
                // The alias did not hold. The temporary was left out of the
                // allocation order above, so it still has neither a register nor
                // a slot - and a vreg with neither reads back as zero.
                self.vreg_spill_slot[av] = ir_fn.total_locals + next_spill;
                next_spill += 1;
            }
        }

        // The absolute-value result takes the register its operand already
        // holds; the merged range above is what makes that safe. If the operand
        // was spilled there is nothing to share and the pair falls back to a
        // slot of its own - the emitter's non-aliased path still saves the
        // compare, it just cannot save the move.
        for (1..@min(@as(usize, max_vreg) + 1, MAX_VREGS)) |av| {
            const asrc = abs_alias[av];
            if (asrc == 0 or asrc >= MAX_VREGS) continue;
            const sr = self.vreg_reg[asrc];
            if (sr != NO_REG and !self.isParkedMagicReg(sr)) {
                self.vreg_reg[av] = sr;
            } else {
                self.vreg_spill_slot[av] = ir_fn.total_locals + next_spill;
                next_spill += 1;
            }
        }

        self.cur_num_spills = next_spill - 1;
        @memset(&self.reg_is_allocated, false);
        for (1..@min(@as(usize, max_vreg) + 1, MAX_VREGS)) |rv| {
            const ar = self.vreg_reg[rv];
            if (ar != NO_REG and ar < 16) self.reg_is_allocated[ar] = true;
        }
        self.cur_callee_count = 0;
        for (CALLEE_SAVED_POOL) |r| {
            if ((used_callee_mask & (@as(u16, 1) << @intCast(r))) != 0) {
                self.cur_callee_regs[self.cur_callee_count] = r;
                self.cur_callee_count += 1;
            }
        }
        // Parked magic multipliers live in callee-saved registers too, so they
        // take part in the prologue/epilogue save-restore like any other.
        for (self.cur_extra_callee[0..self.cur_extra_callee_count]) |r| {
            self.cur_callee_regs[self.cur_callee_count] = r;
            self.cur_callee_count += 1;
        }
    }

    // ═══════════════════════════════════════════════════════════
    // Vreg accessors
    // ═══════════════════════════════════════════════════════════

    fn vregPhys(self: *const IRCodegen, vreg: u16) ?u8 {
        if (vreg == 0 or vreg >= MAX_VREGS) return null;
        // A wide constant that duplicates a kept one is never given a register
        // of its own: its bits already sit in the register of the vreg it
        // mirrors, so every read resolves there. This is checked before the
        // elided test because duplicates are marked elided to keep the
        // allocator away from them.
        const dup = self.vreg_keep_const_dup[vreg];
        if (dup != 0) {
            const dr = self.vreg_reg[dup];
            return if (dr == NO_REG) null else dr;
        }
        if (self.vreg_elided_const[vreg]) return null;
        const r = self.vreg_reg[vreg];
        return if (r == NO_REG) null else r;
    }

    fn movRegZeroNoFlags(self: *IRCodegen, dst: u8) void {
        if (dst >= 8) self.emit8(0x41);
        self.emit8(0xB8 + (dst & 7));
        self.emit32(0);
    }

    fn loadVregToRegNoFlags(self: *IRCodegen, vreg: u16, hw_reg: u8) void {
        if (vreg == 0 or vreg >= MAX_VREGS) {
            self.movRegZeroNoFlags(hw_reg);
            return;
        }
        if (self.vreg_elided_const[vreg]) {
            const imm: u64 = @bitCast(self.vreg_const_imm[vreg]);
            if (imm == 0) {
                self.movRegZeroNoFlags(hw_reg);
            } else {
                self.mov64imm(hw_reg, imm);
            }
            return;
        }
        if (self.vregPhys(vreg)) |phys| {
            if (hw_reg != phys) self.movRegReg(hw_reg, phys);
        } else {
            const slot = self.vreg_spill_slot[vreg];
            if (slot > 0) self.loadSlotToReg(hw_reg, slot) else self.movRegZeroNoFlags(hw_reg);
        }
    }

    fn loadVregToReg(self: *IRCodegen, vreg: u16, hw_reg: u8) void {
        if (vreg == 0 or vreg >= MAX_VREGS) {
            self.xorReg(hw_reg, hw_reg);
            return;
        }
        if (self.vreg_elided_const[vreg]) {
            self.mov64imm(hw_reg, @bitCast(self.vreg_const_imm[vreg]));
            return;
        }
        if (self.vregPhys(vreg)) |phys| {
            self.movRegReg(hw_reg, phys);
        } else {
            const slot = self.vreg_spill_slot[vreg];
            if (slot > 0) self.loadSlotToReg(hw_reg, slot) else self.xorReg(hw_reg, hw_reg);
        }
    }

    fn storeRegToVreg(self: *IRCodegen, hw_reg: u8, vreg: u16) void {
        if (vreg == 0 or vreg >= MAX_VREGS) return;
        // Writing the GPR home behind the cache's back: whatever the cache held
        // for this vreg is no longer the value the home now has, so let it go.
        // Dropping is enough to keep the invariant - the caller is putting the
        // current value into the home right now.
        self.fpCacheDropVreg(vreg);
        if (self.vregPhys(vreg)) |phys| {
            self.movRegReg(phys, hw_reg);
        } else {
            const slot = self.vreg_spill_slot[vreg];
            if (slot > 0) self.storeRegToSlot(hw_reg, slot);
        }
    }

    // ═══════════════════════════════════════════════════════════
    // f64 SSE register cache
    // ═══════════════════════════════════════════════════════════

    /// Does this op produce an f64 value the cache is allowed to hold?
    fn isFpArithOp(op: IROp) bool {
        return switch (op) {
            .fadd, .fsub, .fmul, .fdiv, .itof => true,
            else => false,
        };
    }

    /// Does this op read its f64 operands through the cache? Anything else reads
    /// the GPR home, so a vreg it reads has to keep that home current.
    fn isFpCachedReadOp(op: IROp) bool {
        return switch (op) {
            // `.ftoi` reads its f64 operand through the cache too, so a chain
            // that ends by converting back to an integer reads the last SSE
            // register directly rather than forcing the value home and loading it
            // into a GPR first. The operand stays cached, which also lets the
            // arithmetic that produced it skip its write-through when nothing
            // else reads the home.
            .fadd, .fsub, .fmul, .fdiv, .fcmp_eq, .fcmp_ne, .fcmp_lt, .fcmp_le, .fcmp_gt, .fcmp_ge, .ftoi => true,
            else => false,
        };
    }

    /// REX for an SSE operand pair. `w` is set only for the 66-prefixed movq
    /// forms, where the operand size is what selects the 64-bit GPR; the
    /// F2/F3-prefixed moves and arithmetic ignore it and are emitted without it,
    /// as the surrounding sequences already do.
    fn emitRexSse(self: *IRCodegen, w: bool, reg: u8, rm: u8) void {
        var rex: u8 = if (w) @as(u8, 0x48) else @as(u8, 0x40);
        if (reg >= 8) rex |= 0x04;
        if (rm >= 8) rex |= 0x01;
        if (rex != 0x40) self.emit8(rex);
    }

    // ═══════════════════════════════════════════════════════════
    // VEX-encoded AVX2/FMA helpers
    // ═══════════════════════════════════════════════════════════
    //
    // STATUS: nothing in this file calls these. They are not dead by accident
    // and they are not the path @gemm_f64 takes: the kernel is a
    // position-independent blob compiled from tools/gemm_native.zig (see
    // gemm_blob.zig), because LLVM's register allocation for the 4x4 tile beat
    // anything these could express and because a blob keeps the emitter's
    // hot path free of AVX.
    //
    // They are kept because they are the only place in the repo that encodes a
    // VEX prefix, and the three defects they encode the fixes for - VEX.W in
    // the wrong byte, inverted R/X/B, doubly-inverted vvvv - are the kind that
    // assemble into a *working wrong instruction*. Each one is pinned byte for
    // byte against `as` output in src/bootstrap/tests.zig. Anyone adding AVX to
    // the emitter should start here rather than retyping the prefixes.
    //
    // Every one of these is unit-tested byte for byte in tests.zig. The VEX
    // prefix is assembled from its three bytes rather than hand-typed as a
    // literal, because the R/X/B inversion is the single most common way to
    // get an encoding silently wrong: with REX, bit 3 set means "use the high
    // register"; in VEX, the same logical meaning is encoded as a *cleared*
    // bit. Writing `0x65`/`0x45` by hand encodes the opposite of what it
    // reads like.

    /// Two-byte VEX prefix (C5) for a form whose operands are all in
    /// ymm0..ymm7 and whose memory base is in rax..rdi, L=1. `vvvv` is the
    /// *logical* second source register (0 when the form has none).
    pub fn emitVex2(self: *IRCodegen, r: u8, vvvv: u8, l: bool, pp: u8) void {
        std.debug.assert(r < 16 and vvvv < 16);
        self.emit8(0xC5);
        // R is inverted in VEX: a cleared bit means the register is extended.
        var b: u8 = if (r >= 8) 0x00 else 0x80;
        b |= (~vvvv & 0x0F) << 3;
        if (l) b |= 0x04;
        b |= pp;
        self.emit8(b);
    }

    /// Three-byte VEX prefix (C4). Needed whenever B or X must be encoded, or
    /// the opcode map is not 0F. R/X/B are inverted exactly as described
    /// above; `w` is the VEX.W bit, which lives in bit 7 of the second byte.
    pub fn emitVex3(self: *IRCodegen, r: u8, x: u8, b_reg: u8, vvvv: u8, w: bool, l: bool, pp: u8, mmmmm: u8) void {
        std.debug.assert(r < 16 and x < 16 and b_reg < 16 and vvvv < 16);
        self.emit8(0xC4);
        var b1: u8 = if (r >= 8) 0x00 else 0x80;
        if (x < 8) b1 |= 0x40;
        if (b_reg < 8) b1 |= 0x20;
        b1 |= (mmmmm & 0x1F);
        self.emit8(b1);
        var b2: u8 = 0;
        if (w) b2 |= 0x80;
        b2 |= (~vvvv & 0x0F) << 3;
        if (l) b2 |= 0x04;
        b2 |= pp;
        self.emit8(b2);
    }

    /// Emit `[base + disp]` with the narrowest legal ModRM form. `base & 7 == 4`
    /// (rsp/r12) needs a SIB byte with index=none; `base & 7 == 5` (rbp/r13)
    /// cannot use mod=00 at all, because that encoding means RIP-relative.
    fn emitVexMemOperand(self: *IRCodegen, reg: u8, base: u8, disp: i32) void {
        const needs_disp = disp != 0 or (base & 7) == 5;
        if (!needs_disp) {
            self.emitModRM(0, reg, base);
            if ((base & 7) == 4) self.emit8(0x24);
        } else if (disp >= -128 and disp <= 127) {
            self.emitModRM(1, reg, base);
            if ((base & 7) == 4) self.emit8(0x24);
            self.emit8(@bitCast(@as(i8, @intCast(disp))));
        } else {
            self.emitModRM(2, reg, base);
            if ((base & 7) == 4) self.emit8(0x24);
            self.emit32(@bitCast(disp));
        }
    }

    /// vmovupd ymm<dst>, [base + disp] — VEX.256.66.0F.WIG 10 /r
    /// Unaligned on purpose: buffers come from `@malloc`, which only
    /// guarantees 8-byte alignment.
    pub fn emitVmovupdLoadYmm(self: *IRCodegen, ymm_dst: u8, base: u8, disp: i32) void {
        self.emitVex3(ymm_dst, 0, base, 0, false, true, 1, 1);
        self.emit8(0x10);
        self.emitVexMemOperand(ymm_dst, base, disp);
    }

    /// vmovupd [base + disp], ymm<src> — VEX.256.66.0F.WIG 11 /r
    pub fn emitVmovupdStoreYmm(self: *IRCodegen, base: u8, disp: i32, ymm_src: u8) void {
        self.emitVex3(ymm_src, 0, base, 0, false, true, 1, 1);
        self.emit8(0x11);
        self.emitVexMemOperand(ymm_src, base, disp);
    }

    /// vbroadcastsd ymm<dst>, [base + disp] — VEX.256.66.0F38.W0 19 /r
    pub fn emitVbroadcastsdYmm(self: *IRCodegen, ymm_dst: u8, base: u8, disp: i32) void {
        self.emitVex3(ymm_dst, 0, base, 0, false, true, 1, 2);
        self.emit8(0x19);
        self.emitVexMemOperand(ymm_dst, base, disp);
    }

    /// vfmadd231pd ymm<dst>, ymm<src1>, ymm<src2> — VEX.256.66.0F38.W1 B8 /r
    /// dst = src1 * src2 + dst. The 231 form keeps the accumulator in place,
    /// so the inner loop issues no moves at all.
    pub fn emitVfmadd231pdYmm(self: *IRCodegen, ymm_dst: u8, ymm_src1: u8, ymm_src2: u8) void {
        self.emitVex3(ymm_dst, 0, ymm_src2, ymm_src1, true, true, 1, 2);
        self.emit8(0xB8);
        self.emitModRM(3, ymm_dst, ymm_src2);
    }

    /// vxorpd ymm<dst>, ymm<src1>, ymm<src2> — VEX.256.66.0F.WIG 57 /r
    pub fn emitVxorpdYmm(self: *IRCodegen, ymm_dst: u8, ymm_src1: u8, ymm_src2: u8) void {
        self.emitVex3(ymm_dst, 0, ymm_src2, ymm_src1, false, true, 1, 1);
        self.emit8(0x57);
        self.emitModRM(3, ymm_dst, ymm_src2);
    }

    /// vzeroupper — C5 F8 77. Mandatory before returning from any AVX path:
    /// the rest of this codegen emits legacy SSE2, and a dirty upper YMM state
    /// costs a transition penalty on every SSE instruction that follows.
    pub fn emitVzeroupper(self: *IRCodegen) void {
        self.emit8(0xC5);
        self.emit8(0xF8);
        self.emit8(0x77);
    }

    /// cpuid — 0F A2. Clobbers eax, ebx, ecx, edx.
    pub fn emitCpuid(self: *IRCodegen) void {
        self.emit8(0x0F);
        self.emit8(0xA2);
    }

    /// xgetbv — 0F 01 D0. Reads the XCR named by ecx into edx:eax.
    pub fn emitXgetbv(self: *IRCodegen) void {
        self.emit8(0x0F);
        self.emit8(0x01);
        self.emit8(0xD0);
    }

    // ── rbp-relative frame access (used by the @gemm_f64 routine) ──────
    /// mov r64<dst>, [rbp + disp]
    fn loadFrameToReg(self: *IRCodegen, dst: u8, disp: i32) void {
        std.debug.assert(disp < 0 and disp >= -4096);
        self.emit8(if (dst >= 8) 0x4C else 0x48);
        self.emit8(0x8B);
        if (disp >= -128) {
            self.emitModRM(1, dst, 5);
            self.emit8(@bitCast(@as(i8, @intCast(disp))));
        } else {
            self.emitModRM(2, dst, 5);
            self.emit32(@bitCast(disp));
        }
    }

    /// mov [rbp + disp], r64<src>
    fn storeFrameFromReg(self: *IRCodegen, src: u8, disp: i32) void {
        std.debug.assert(disp < 0 and disp >= -4096);
        self.emit8(if (src >= 8) 0x4C else 0x48);
        self.emit8(0x89);
        if (disp >= -128) {
            self.emitModRM(1, src, 5);
            self.emit8(@bitCast(@as(i8, @intCast(disp))));
        } else {
            self.emitModRM(2, src, 5);
            self.emit32(@bitCast(disp));
        }
    }

    /// movsd xmm<dst>, [base + disp] — F2 0F 10 /r
    fn emitMovsdLoad(self: *IRCodegen, xmm_dst: u8, base: u8, disp: i32) void {
        std.debug.assert(xmm_dst < 16);
        self.emit8(0xF2);
        self.emitRexSse(false, xmm_dst, base);
        self.emit8(0x0F);
        self.emit8(0x10);
        self.emitVexMemOperand(xmm_dst, base, disp);
    }

    /// movsd [base + disp], xmm<src> — F2 0F 11 /r
    fn emitMovsdStore(self: *IRCodegen, base: u8, disp: i32, xmm_src: u8) void {
        self.emit8(0xF2);
        self.emitRexSse(false, xmm_src, base);
        self.emit8(0x0F);
        self.emit8(0x11);
        self.emitVexMemOperand(xmm_src, base, disp);
    }

    /// mulsd xmm<dst>, [base + disp] — F2 0F 59 /r
    fn emitMulsdMem(self: *IRCodegen, xmm_dst: u8, base: u8, disp: i32) void {
        self.emit8(0xF2);
        self.emitRexSse(false, xmm_dst, base);
        self.emit8(0x0F);
        self.emit8(0x59);
        self.emitVexMemOperand(xmm_dst, base, disp);
    }

    /// addsd xmm<dst>, xmm<src> — F2 0F 58 /r
    fn emitAddsdXmm(self: *IRCodegen, xmm_dst: u8, xmm_src: u8) void {
        self.emit8(0xF2);
        self.emitRexSse(false, xmm_dst, xmm_src);
        self.emit8(0x0F);
        self.emit8(0x58);
        self.emitModRM(3, xmm_dst, xmm_src);
    }

    /// imul r64<dst>, r64<src> — REX.W 0F AF /r
    fn emitImulRegReg(self: *IRCodegen, dst: u8, src: u8) void {
        self.emitRex(dst, src);
        self.emit8(0x0F);
        self.emit8(0xAF);
        self.emitModRM(3, dst, src);
    }

    /// cmp r64<reg>, imm32 (sign-extended) — REX.W 81 /7
    fn emitCmpRegImm(self: *IRCodegen, reg: u8, imm: i32) void {
        self.emit8(if (reg >= 8) 0x49 else 0x48);
        self.emit8(0x81);
        self.emit8(0xF8 | (reg & 7));
        self.emit32(@bitCast(imm));
    }

    /// add r64<dst>, r64<src> — REX.W 01 /r
    fn emitAddRegReg(self: *IRCodegen, dst: u8, src: u8) void {
        self.emitRex(src, dst);
        self.emit8(0x01);
        self.emitModRM(3, src, dst);
    }

    /// lfence — 0F AE E8
    fn emitLfence(self: *IRCodegen) void {
        self.emit8(0x0F);
        self.emit8(0xAE);
        self.emit8(0xE8);
    }

    /// movq xmm<dst>, r64<src> — 66 REX.W 0F 6E /r
    fn movqGprToXmm(self: *IRCodegen, xmm_dst: u8, gpr_src: u8) void {
        self.emit8(0x66);
        self.emitRexSse(true, xmm_dst, gpr_src);
        self.emit8(0x0F);
        self.emit8(0x6E);
        self.emitModRM(3, xmm_dst, gpr_src);
    }

    /// movq r64<dst>, xmm<src> — 66 REX.W 0F 7E /r
    fn movqXmmToGpr(self: *IRCodegen, gpr_dst: u8, xmm_src: u8) void {
        self.emit8(0x66);
        self.emitRexSse(true, xmm_src, gpr_dst);
        self.emit8(0x0F);
        self.emit8(0x7E);
        self.emitModRM(3, xmm_src, gpr_dst);
    }

    /// movsd xmm<dst>, xmm<src> — F2 0F 10 /r. The prefix is what separates
    /// this from movss (F3), which moves 32 bits and zeroes the rest of the
    /// register: on an f64 bit pattern that silently halves the value.
    fn movsdXmmXmm(self: *IRCodegen, xmm_dst: u8, xmm_src: u8) void {
        self.emit8(0xF2);
        self.emitRexSse(false, xmm_dst, xmm_src);
        self.emit8(0x0F);
        self.emit8(0x10);
        self.emitModRM(3, xmm_dst, xmm_src);
    }

    /// addsd / subsd / mulsd / divsd xmm<dst>, xmm<src> — F2 0F <op> /r
    fn sse2ArithXmm(self: *IRCodegen, op: IROp, xmm_dst: u8, xmm_src: u8) void {
        self.emit8(0xF2);
        self.emitRexSse(false, xmm_dst, xmm_src);
        self.emit8(0x0F);
        self.emit8(switch (op) {
            .fadd => @as(u8, 0x58),
            .fsub => @as(u8, 0x5C),
            .fmul => @as(u8, 0x59),
            .fdiv => @as(u8, 0x5E),
            else => @as(u8, 0x58),
        });
        self.emitModRM(3, xmm_dst, xmm_src);
    }

    /// ucomisd, with the same operand order the GPR sequence uses: for the two
    /// "less than" flavours the operands are swapped so that the seta/setae the
    /// caller emits yields false on NaN.
    fn ucomisdXmm(self: *IRCodegen, op: IROp, s1_xmm: u8, s2_xmm: u8) void {
        const swap = (op == .fcmp_lt or op == .fcmp_le);
        const a: u8 = if (swap) s2_xmm else s1_xmm;
        const b: u8 = if (swap) s1_xmm else s2_xmm;
        self.emit8(0x66);
        self.emitRexSse(false, a, b);
        self.emit8(0x0F);
        self.emit8(0x2E);
        self.emitModRM(3, a, b);
    }

    /// The comparison the SSE cache cannot serve: both operands are moved into
    /// xmm0/xmm1 from their GPR homes and compared there. xmm0 and xmm1 are the
    /// emitter's scratch and the cache only ever holds xmm4..xmm15, so this
    /// cannot disturb a cached value.
    fn emitUcomisdFromGprs(self: *IRCodegen, inst: IRInst) void {
        const s1_reg: u8 = self.vregPhys(inst.src1) orelse blk: {
            self.loadVregToReg(inst.src1, 0);
            break :blk 0;
        };
        const s2_reg: u8 = self.vregPhys(inst.src2) orelse blk: {
            self.loadVregToReg(inst.src2, 1);
            break :blk 1;
        };
        // movq xmm0, s1_reg; movq xmm1, s2_reg
        self.emit8(0x66);
        self.emit8(if (s1_reg >= 8) 0x49 else 0x48);
        self.emit8(0x0F);
        self.emit8(0x6E);
        self.emit8(0xC0 | (s1_reg & 7));
        self.emit8(0x66);
        self.emit8(if (s2_reg >= 8) 0x49 else 0x48);
        self.emit8(0x0F);
        self.emit8(0x6E);
        self.emit8(0xC8 | (s2_reg & 7));
        if (inst.op == .fcmp_lt or inst.op == .fcmp_le) {
            // ucomisd xmm1, xmm0 (swap operands so seta/setae yields false on NaN)
            self.emit8(0x66);
            self.emit8(0x0F);
            self.emit8(0x2E);
            self.emit8(0xC8);
        } else {
            // ucomisd xmm0, xmm1
            self.emit8(0x66);
            self.emit8(0x0F);
            self.emit8(0x2E);
            self.emit8(0xC1);
        }
    }

    /// Frame displacement of a spill slot, shared with loadSlotToReg so the two
    /// encodings cannot drift apart.
    fn slotDisp(self: *const IRCodegen, slot: u32) i32 {
        const eff_slot: u32 = slot + @as(u32, if (self.cur_canary_active) 1 else 0);
        return -@as(i32, @intCast(eff_slot)) * 8;
    }

    /// movsd xmm<reg>, [rbp + disp] — F2 0F 10 /r
    fn movsdXmmFromSlot(self: *IRCodegen, xmm: u8, slot: u32) void {
        const disp = self.slotDisp(slot);
        self.emit8(0xF2);
        self.emitRexSse(false, xmm, 5);
        self.emit8(0x0F);
        self.emit8(0x10);
        if (disp >= -128 and disp <= 127) {
            self.emit8(0x45 | ((xmm & 7) << 3));
            self.emit8(@intCast(disp & 0xFF));
        } else {
            self.emit8(0x85 | ((xmm & 7) << 3));
            self.emit32(@bitCast(disp));
        }
    }

    /// movsd [rbp + disp], xmm<reg> — F2 0F 11 /r
    fn movsdSlotFromXmm(self: *IRCodegen, slot: u32, xmm: u8) void {
        const disp = self.slotDisp(slot);
        self.emit8(0xF2);
        self.emitRexSse(false, xmm, 5);
        self.emit8(0x0F);
        self.emit8(0x11);
        if (disp >= -128 and disp <= 127) {
            self.emit8(0x45 | ((xmm & 7) << 3));
            self.emit8(@intCast(disp & 0xFF));
        } else {
            self.emit8(0x85 | ((xmm & 7) << 3));
            self.emit32(@bitCast(disp));
        }
    }

    fn fpCacheReset(self: *IRCodegen, n_vregs: usize) void {
        @memset(self.fp_xmm[0..n_vregs], NO_XMM);
        @memset(self.fp_xmm_owner[0..16], 0);
        self.fp_xmm_clock = FP_XMM_FIRST;
    }

    /// Release the SSE register holding `vreg` without writing anything back.
    fn fpCacheDropVreg(self: *IRCodegen, vreg: u16) void {
        if (vreg == 0 or vreg >= MAX_VREGS) return;
        // A web member is not released at its last use inside the loop: the next
        // iteration reads it again, and the register is reserved for the web for
        // as long as the interval is being emitted. Forgetting it here would make
        // the next read reload the home, which is the round trip the reservation
        // exists to remove.
        if (self.fp_pin_active and self.fpWebOf(vreg) != NO_WEB) return;
        const x = self.fp_xmm[vreg];
        if (x == NO_XMM) return;
        // A vreg whose last use is a direct-xmm store skipped the GPR write-through
        // at its definition, so its home is stale. If the register is being dropped
        // before the store fires (by a call, a block boundary, or an eviction), the
        // home must be brought current here so the store's GPR fallback reads the
        // right value.
        if (self.fp_store_last_use[vreg]) {
            const xc: u8 = @intCast(x);
            self.fpStoreHomeFromXmm(vreg, xc);
        }
        self.fp_xmm[vreg] = NO_XMM;
        if (self.fp_xmm_owner[x] == vreg) self.fp_xmm_owner[x] = 0;
    }

    /// Write an SSE register's f64 into `vreg`'s home, whichever form the
    /// allocator gave it - a GPR that carries the bits, or a spill slot. Does
    /// nothing when the vreg has no home to write.
    fn fpStoreHomeFromXmm(self: *IRCodegen, vreg: u16, xmm: u8) void {
        if (vreg == 0 or vreg >= MAX_VREGS) return;
        if (self.vregPhys(vreg)) |phys| {
            self.movqXmmToGpr(phys, xmm);
            return;
        }
        const slot = self.vreg_spill_slot[vreg];
        if (slot > 0) self.movsdSlotFromXmm(slot, xmm);
    }

    /// Write a cached value back to its GPR home, then release the register.
    ///
    /// Only one kind of value can have a stale home: an FP result that the
    /// analysis proved private, whose store deliberately skipped the GPR. Every
    /// other cached value is a wide constant, and a constant's home is
    /// materialised by its own definition or parked by the prologue - writing
    /// the SSE register back over it would replace a value that is correct on
    /// every path with one that was loaded on this path only. So constants are
    /// simply dropped, and an escaped result is dropped too because its home was
    /// written through at the store.
    fn fpCacheWriteBack(self: *IRCodegen, vreg: u16) void {
        const x = self.fp_xmm[vreg];
        if (x == NO_XMM) return;
        // A vreg whose last use is a direct-xmm store skipped the GPR write-through
        // at its definition, so its home is stale. If the register is evicted
        // before the store fires, the home must be brought current here so the
        // store's GPR fallback reads the right value.
        if (self.fp_vreg[vreg] and (!self.fp_escaped[vreg] or self.fp_store_last_use[vreg])) {
            self.fpStoreHomeFromXmm(vreg, x);
        }
        self.fpCacheDropVreg(vreg);
    }

    /// Empty the cache at a point where the instruction stream carries on
    /// afterwards. A private FP result has no home store - the register is its
    /// only copy - so every one of them has to be written back first, or the
    /// reads that follow would go to a home nobody ever wrote. A pinned or web
    /// register is left to the machinery that owns it.
    fn fpCacheFlushAll(self: *IRCodegen) void {
        for (FP_XMM_FIRST..FP_XMM_LAST + 1) |x| {
            if ((self.fp_pin_mask & (@as(u16, 1) << @intCast(x))) != 0) continue;
            const v = self.fp_xmm_owner[x];
            if (v == 0 or v >= MAX_VREGS) continue;
            self.fpCacheWriteBack(v);
        }
        self.fpCacheDropAll(0xFFFF, 0xFFFF, true);
    }

    /// Forget every cached value, emitting nothing. Safe at any op that can
    /// clobber the SSE registers: a vreg live across such an op is escaped, so
    /// its home is already current, and one that is not live across it is never
    /// read again.
    ///
    /// `cur_bi` is the block being entered and `prev_bi` the block emitted
    /// immediately before it in emission order. A vreg whose last use is a
    /// store in `cur_bi` keeps its mapping only when `prev_bi` is its
    /// definition block AND `prev_bi` contains no call-clobbering op: the
    /// emission order places fall-through targets right after their source, so
    /// the SSE register physically still holds the value with no call in
    /// between (vreg_crosses_call is already false). A call's codegen uses raw
    /// SSE registers outside the cache machinery, so the registers are
    /// physically clobbered even though the call-site drop clears the mappings;
    /// preserving across such a boundary would resurrect a stale register. Any
    /// other predecessor path would have dropped the mapping at its own
    /// boundary. If the register is later evicted before the store fires,
    /// fpCacheWriteBack writes the home and the store falls back to the GPR
    /// path.
    fn fpCacheDropAll(self: *IRCodegen, prev_bi: u16, cur_bi: u16, call_clobber: bool) void {
        for (FP_XMM_FIRST..FP_XMM_LAST + 1) |x| {
            const v = self.fp_xmm_owner[x];
            if (v == 0) continue;
            if (self.fp_store_last_use[v] and
                self.fp_store_block[v] == cur_bi and
                self.fp_def_block[v] == prev_bi and
                !self.fp_block_has_call[prev_bi])
            {
                continue;
            }
            // A vreg whose last use is a direct-xmm store skipped the GPR
            // write-through at its definition, so its home is stale. If the
            // register is being dropped before the store fires (by a call or a
            // non-fall-through block boundary), the home must be brought current
            // here so the store's GPR fallback reads the right value.
            if (self.fp_store_last_use[v]) {
                const xc: u8 = @intCast(x);
                self.fpStoreHomeFromXmm(v, xc);
            }
            self.fp_xmm[v] = NO_XMM;
            self.fp_xmm_owner[x] = 0;
            // A call-clobbering op drops the whole FP cache but leaves GPR
            // mappings intact. For fp_store_last_use vregs the home was never
            // written through at definition, so a surviving GPR mapping points
            // at a stale register. Clear it so the store's GPR fallback
            // reloads from the spill slot instead of reading garbage. Only at
            // call clobbers, not at block boundaries, where the GPR mapping
            // is still valid for the next block's reads.
            if (call_clobber and self.fp_store_last_use[v]) {
                self.vreg_reg[v] = NO_REG;
            }
        }
        // One register carries every member of a web, and an owner slot names
        // only one of them, so the rest are cleared here rather than left
        // pointing at a register the loop is no longer emitting.
        for (0..self.fp_web_count) |w| {
            for (self.fp_web_mem[w][0..self.fp_web_nmem[w]]) |m| {
                self.fp_xmm[m] = NO_XMM;
            }
        }
    }

    fn fpCacheAssign(self: *IRCodegen, vreg: u16, x: u8) u8 {
        self.fp_xmm[vreg] = x;
        self.fp_xmm_owner[x] = vreg;
        return x;
    }

    /// Reserve an SSE register for `vreg`. A register reserved for a pinned loop
    /// constant is never handed out anywhere in the function, not just inside the
    /// loop: the loads are emitted at the end of a predecessor block, ahead of
    /// its terminator, and an operand of that very terminator must not claim the
    /// register the loads have just filled. `protect` is a bitmask of registers
    /// that must not be evicted, because the instruction being emitted already
    /// loaded an operand into them. Returns null when nothing can be reserved
    /// and the caller has to fall back to its GPR sequence.
    fn fpCacheAcquire(self: *IRCodegen, vreg: u16, protect: u16) ?u8 {
        if (vreg == 0 or vreg >= MAX_VREGS) return null;
        if (self.fp_xmm[vreg] != NO_XMM) return self.fp_xmm[vreg];
        for (FP_XMM_FIRST..FP_XMM_LAST + 1) |x| {
            if (self.fp_xmm_owner[x] != 0) continue;
            if ((self.fp_pin_mask & (@as(u16, 1) << @intCast(x))) != 0) continue;
            return self.fpCacheAssign(vreg, @intCast(x));
        }
        var tried: usize = 0;
        while (tried < FP_XMM_COUNT) : (tried += 1) {
            const x = self.fp_xmm_clock;
            self.fp_xmm_clock = if (x >= FP_XMM_LAST) FP_XMM_FIRST else x + 1;
            if ((protect & (@as(u16, 1) << @intCast(x))) != 0) continue;
            if ((self.fp_pin_mask & (@as(u16, 1) << @intCast(x))) != 0) continue;
            const victim = self.fp_xmm_owner[x];
            if (victim == 0 or victim == vreg) continue;
            self.fpCacheWriteBack(victim);
            return self.fpCacheAssign(vreg, x);
        }
        return null;
    }

    /// Read a vreg's f64 value out of wherever the allocator put it.
    fn fpLoadHomeToXmm(self: *IRCodegen, vreg: u16, xmm_dst: u8) bool {
        if (self.vregPhys(vreg)) |phys| {
            self.movqGprToXmm(xmm_dst, phys);
            return true;
        }
        if (self.vreg_elided_const[vreg]) {
            self.mov64imm(0, @bitCast(self.vreg_const_imm[vreg]));
            self.movqGprToXmm(xmm_dst, 0);
            return true;
        }
        const slot = self.vreg_spill_slot[vreg];
        if (slot > 0) {
            self.movsdXmmFromSlot(xmm_dst, slot);
            return true;
        }
        return false;
    }

    /// Resolve an f64 operand to an SSE register, in order of preference: the
    /// register the value already occupies, which costs no instruction at all; a
    /// register of its own when the value is an immutable constant, which costs
    /// one load now and nothing for the rest of the loop; and finally `scratch`,
    /// which costs one load here. Returns null when the value cannot be brought
    /// into an SSE register at all, and the caller falls back to its GPR path.
    ///
    /// `protect` is a bitmask of registers that must survive, because the
    /// instruction being emitted already holds something in them.
    fn fpOperandXmm(self: *IRCodegen, vreg: u16, scratch: u8, protect: u16) ?u8 {
        if (vreg == 0 or vreg >= MAX_VREGS) return null;
        const held = self.fp_xmm[vreg];
        if (held != NO_XMM) return held;
        // The language has no float literal opcode: an f64 constant is a
        // `.const_int` whose immediate is the bit pattern, so `vreg_const_known`
        // is what marks a value as immutable here. Such a vreg deserves an SSE
        // register of its own even when the allocator parked it in a GPR or
        // spilled it to a slot, because a loop reads the same literal factors
        // over and over.
        if (self.vreg_const_known[vreg]) {
            if (self.fpCacheAcquire(vreg, protect)) |xc| {
                if (xc != scratch and self.fpLoadHomeToXmm(vreg, xc)) return xc;
                self.fpCacheDropVreg(vreg);
            }
        }
        if (!self.fpLoadHomeToXmm(vreg, scratch)) return null;
        return scratch;
    }

    /// Bring `vreg`'s f64 value into `xmm_dst` itself, which is what the first
    /// operand of a binary SSE op needs: the instruction writes its destination,
    /// so the value has to be there rather than merely reachable.
    fn fpLoadToXmm(self: *IRCodegen, vreg: u16, xmm_dst: u8, protect: u16) bool {
        if (vreg == 0 or vreg >= MAX_VREGS) return false;
        const held = self.fp_xmm[vreg];
        if (held == xmm_dst) return true;
        if (held != NO_XMM) {
            self.movsdXmmXmm(xmm_dst, held);
            return true;
        }
        if (self.vreg_const_known[vreg]) {
            if (self.fpCacheAcquire(vreg, protect)) |xc| {
                if (xc != xmm_dst and self.fpLoadHomeToXmm(vreg, xc)) {
                    self.movsdXmmXmm(xmm_dst, xc);
                    return true;
                }
                self.fpCacheDropVreg(vreg);
            }
        }
        return self.fpLoadHomeToXmm(vreg, xmm_dst);
    }

    /// Publish an FP result: `xmm_src` holds `vreg`'s new value and belongs to
    /// it. An escaped vreg also gets the write-through to its GPR home, because
    /// something outside the cache reads it from there — unless its last use is
    /// a memory store in this same block (fp_store_last_use), in which case the
    /// store reads the value straight out of the SSE register and the home is
    /// never consulted again, so the write-through is pure waste.
    fn fpPublish(self: *IRCodegen, vreg: u16, xmm_src: u8) void {
        if (!self.fp_escaped[vreg]) return;
        if (self.fp_store_last_use[vreg]) return;
        self.fpStoreHomeFromXmm(vreg, xmm_src);
    }

    /// Emit an f64 add/sub/mul/div entirely in SSE registers. Returns false when
    /// the cache cannot serve it, and the caller then emits its GPR sequence.
    fn fpEmitArith(self: *IRCodegen, inst: IRInst) bool {
        if (!self.fp_xmm_cache_on) return false;
        const d = inst.dest;
        if (d == 0 or d >= MAX_VREGS) return false;
        // A dest whose web has a reserved register writes that register, so
        // `s = s + x` is one in-place addsd instead of a copy out and a copy back,
        // and a first operand from the same web is already there. For any other
        // dest an in-place update would overwrite one of its own operands, and
        // `d == src2` stays rejected even for a web member because SSE arithmetic
        // writes its first operand, which would reverse the order.
        const d_web = self.fpWebRegHere(d);
        if (d == inst.src2) return false;
        if (d == inst.src1 and d_web == null) return false;
        if (!self.fp_vreg[d]) return false;
        if (self.vreg_fold_away[d]) return false;
        // A vreg with no home cannot be written back when it is evicted, so
        // there would be nothing to reload from later.
        if (self.vregPhys(d) == null and self.vreg_spill_slot[d] == 0) return false;
        const s1 = inst.src1;
        const s2 = inst.src2;

        // A first operand that is already in SSE and dies right here hands its
        // register over to the result. That is what turns a chain like x*c+d into
        // two arithmetic instructions with no move in between, instead of
        // copying every intermediate into a fresh register.
        const h1: u8 = if (s1 != 0 and s1 < MAX_VREGS) self.fp_xmm[s1] else NO_XMM;
        var xr: u8 = NO_XMM;
        if (d_web) |rx| {
            // The result has to land in the web's register, so the first operand
            // is brought there. When it is a member of the same web it is already
            // there and this costs nothing; when it is a temporary that dies here,
            // the handover below has already computed it into this very register.
            xr = rx;
            if (!self.fpLoadToXmm(s1, xr, @as(u16, 1) << @intCast(xr))) return false;
        } else if (h1 != NO_XMM and s1 != s2 and !self.vreg_const_known[s1] and
            self.vreg_last_use[s1] == self.cur_inst_pos)
        {
            xr = h1;
            self.fp_xmm[s1] = NO_XMM;
            self.fp_xmm[d] = xr;
            self.fp_xmm_owner[xr] = d;
        } else {
            xr = self.fpCacheAcquire(d, 0) orelse return false;
            if (!self.fpLoadToXmm(s1, xr, @as(u16, 1) << @intCast(xr))) {
                self.fpCacheDropVreg(d);
                return false;
            }
        }
        const s2r = self.fpOperandXmm(s2, 0, @as(u16, 1) << @intCast(xr)) orelse {
            // Declining here is not the same as declining at the top: `xr`
            // already holds the first operand, and when the handover above gave
            // this register to the result it also released the operand's own, so
            // the caller's repair would find nothing cached to write back. Store
            // it from the register that holds it, or a private first operand
            // would reach the GPR fallback with a home nobody ever wrote.
            self.fpStoreHomeFromXmm(s1, xr);
            self.fpCacheDropVreg(d);
            return false;
        };
        const s1_taken = (h1 != NO_XMM and xr == h1);
        self.sse2ArithXmm(inst.op, xr, s2r);
        // A web member's home is written whether or not the analysis considers
        // the value escaped: from here on the register is what the loop reads, so
        // the home is the only copy anybody else can see.
        if (d_web != null) self.fpWebStoreHome(d, xr) else self.fpPublish(d, xr);
        // Release an operand that dies here. Freeing the register is the cheap
        // half of this; the load-bearing half is that a cached value never
        // outlives the vreg it belongs to. An in-place alias reuses a register
        // the moment its owner is dead, so a value left in the cache past its
        // last use could be written back over a home the allocator has already
        // handed to something else.
        if (!s1_taken and s1 != 0 and s1 < MAX_VREGS and !self.vreg_const_known[s1] and
            self.vreg_last_use[s1] == self.cur_inst_pos) self.fpCacheDropVreg(s1);
        if (s2 != 0 and s2 < MAX_VREGS and !self.vreg_const_known[s2] and
            self.vreg_last_use[s2] == self.cur_inst_pos) self.fpCacheDropVreg(s2);
        return true;
    }

    /// Put an f64 comparison's two operands in SSE registers and run ucomisd,
    /// leaving the flags for the caller's setcc sequence. Returns false when the
    /// cache cannot serve it. A comparison consumes its operands and defines no
    /// f64, so nothing is claimed for a result and nothing is evicted for one.
    fn fpEmitCompare(self: *IRCodegen, inst: IRInst) bool {
        if (!self.fp_xmm_cache_on) return false;
        if (inst.src1 == 0 or inst.src1 >= MAX_VREGS) return false;
        if (inst.src2 == 0 or inst.src2 >= MAX_VREGS) return false;
        // Both operands are compared where they already sit; xmm0 and xmm1 are
        // scratch for the ones that are not in a register yet.
        const a = self.fpOperandXmm(inst.src1, 0, 0) orelse return false;
        const b = self.fpOperandXmm(inst.src2, 1, @as(u16, 1) << @intCast(a)) orelse return false;
        self.ucomisdXmm(inst.op, a, b);
        // Same last-use release as in fpEmitArith.
        for ([2]u16{ inst.src1, inst.src2 }) |v| {
            if (v == 0 or v >= MAX_VREGS) continue;
            if (self.vreg_const_known[v]) continue;
            if (self.vreg_last_use[v] == self.cur_inst_pos) self.fpCacheDropVreg(v);
        }
        return true;
    }

    /// Pick one loop in this function whose literal factors are worth keeping in
    /// SSE registers across the back edge, and the registers to keep them in.
    ///
    /// The cache is emptied at every block boundary because a value loaded on one
    /// path cannot be assumed resident on another. A constant differs in the one
    /// respect that matters here: its home is never written, so loading it early
    /// is always right, and leaving the loop owes nothing. That is what makes
    /// this safe where pinning a loop-carried *value* would not be, since that one
    /// would need a write-back at every exit of the loop.
    ///
    /// Residency still has to hold on every path into the loop, so the interval
    /// has to be entered only through its header: the back edge preserves the
    /// registers because nothing in the interval clobbers the SSE file or leaves
    /// for an out-of-line region that comes back, and the blocks outside the
    /// interval that jump into the header get the loads at the end of their own
    /// body, and a constant qualifies only when the allocator's live range for it
    /// covers every one of those tails, so a load cannot read a home that has not
    /// been written yet on that path, or one that has already been handed to
    /// somebody else.
    fn analyzeFpPins(self: *IRCodegen, ir_fn: *const IRFn) void {
        self.fp_pin_lo = 0xFFFF;
        self.fp_pin_hi = 0;
        self.fp_pin_count = 0;
        self.fp_pin_npreds = 0;
        self.fp_pin_mask = 0;
        self.fp_pin_active = false;
        self.fp_web_count = 0;
        @memset(&self.fp_vreg_web, NO_WEB);
        @memset(&self.fp_web_publish, false);
        if (!self.fp_xmm_cache_on) return;
        if (!self.fp_pin_on and !self.fp_web_on) return;
        const nb = ir_fn.block_count;
        if (nb < 2 or nb > ir_mod.MAX_BLOCKS_PER_FN) return;
        // The same interval view of a loop the constant analysis uses: a back
        // edge is a terminator target whose block index is not after the block it
        // sits in, and the loop is the interval between the two. Header 0 is
        // skipped because nothing inside the function jumps into it, so there is
        // no tail to put the loads in - and its terminator is the one the
        // shrink-wrap path rewrites.
        // compileFn builds `block_base_pos` later than this runs, and the
        // numbering is the same cumulative sum of instruction counts.
        var base: [ir_mod.MAX_BLOCKS_PER_FN]u32 = @splat(0);
        {
            var acc: u32 = 0;
            for (0..nb) |b| {
                base[b] = acc;
                acc += ir_fn.blocks[b].inst_count;
            }
        }
        var latch: u16 = 1;
        while (latch < nb) : (latch += 1) {
            const lblk = &ir_fn.blocks[latch];
            if (lblk.inst_count == 0) continue;
            const term = lblk.insts[lblk.inst_count - 1];
            var back: [2]u16 = .{ 0xFFFF, 0xFFFF };
            if (term.op == .jump and term.target_block <= latch) back[0] = term.target_block;
            if (term.op == .cond_jump) {
                if (term.target_block <= latch) back[0] = term.target_block;
                if (term.alt_block <= latch) back[1] = term.alt_block;
            }
            for (back) |hdr| {
                if (hdr == 0xFFFF or hdr < 1 or hdr >= nb) continue;
                if (self.tryPinLoop(ir_fn, hdr, latch, &base)) return;
            }
        }
    }

    /// Check one candidate loop interval and, if it qualifies, record the pins.
    fn tryPinLoop(self: *IRCodegen, ir_fn: *const IRFn, lo: u16, hi: u16, base: []const u32) bool {
        const nb = ir_fn.block_count;
        var np: u8 = 0;
        var plist: [FP_PIN_MAX_PREDS]u16 = undefined;
        for (0..nb) |p| {
            const pblk = &ir_fn.blocks[p];
            if (pblk.inst_count == 0) continue;
            const pt = pblk.insts[pblk.inst_count - 1];
            var succ: [2]u16 = .{ 0xFFFF, 0xFFFF };
            if (pt.op == .jump) succ[0] = pt.target_block;
            if (pt.op == .cond_jump) {
                succ[0] = pt.target_block;
                succ[1] = pt.alt_block;
            }
            const inside = (p >= lo and p <= hi);
            for (succ) |t| {
                if (t == 0xFFFF or t >= nb) continue;
                if (t == lo) {
                    if (inside) continue; // the back edge
                    if (np == FP_PIN_MAX_PREDS) return false;
                    plist[np] = @intCast(p);
                    np += 1;
                }
                // An edge from outside into the interior of the interval would
                // reach a block that assumes the pins are already loaded.
                if (t > lo and t <= hi and !inside) return false;
            }
        }
        if (np == 0) return false;
        var fp_ops: usize = 0;
        var cnt: usize = 0;
        var vr: [FP_PIN_MAX]u16 = undefined;
        var bi: u16 = lo;
        while (bi <= hi) : (bi += 1) {
            const blk = &ir_fn.blocks[bi];
            for (blk.insts[0..blk.inst_count]) |inst| {
                if (isCallClobberingOp(inst.op)) return false;
                switch (inst.op) {
                    // The 64-bit division helpers are emitted out of line and
                    // jump back into the block, so the SSE file would not
                    // survive them. Trap bodies do not come back, and the
                    // runtime routines stay inside xmm0..xmm3.
                    .div, .udiv, .mod, .umod => return false,
                    else => {},
                }
                if (!isFpCachedReadOp(inst.op)) continue;
                fp_ops += 1;
                for ([2]u16{ inst.src1, inst.src2 }) |v| {
                    if (v == 0 or v >= MAX_VREGS) continue;
                    if (!self.vreg_const_known[v]) continue;
                    if (!self.constHomeCovers(ir_fn, v, plist[0..np], base)) continue;
                    var seen = false;
                    for (vr[0..cnt]) |u| {
                        if (u == v) seen = true;
                    }
                    if (seen or cnt == FP_PIN_MAX) continue;
                    vr[cnt] = v;
                    cnt += 1;
                }
            }
        }
        // The loop-carried values of the same interval, as phi webs. This runs
        // before the decision so that a loop with nothing to pin but something to
        // carry is still worth claiming.
        self.analyzeFpWebs(ir_fn, lo, hi);
        if (fp_ops < 2) return false;
        const keep = if (self.fp_pin_on) cnt else 0;
        if (keep == 0 and self.fp_web_count == 0) return false;
        self.fp_pin_lo = lo;
        self.fp_pin_hi = hi;
        self.fp_pin_count = @intCast(keep);
        self.fp_pin_npreds = np;
        for (0..np) |i| self.fp_pin_preds[i] = plist[i];
        // Reserved from the top of the range down, so the round-robin hand that
        // starts at FP_XMM_FIRST keeps the low registers for a loop's
        // intermediates: a low xmm number needs no REX.B, which makes every
        // instruction reading it a byte shorter.
        var next_x: usize = FP_XMM_LAST + 1;
        for (0..keep) |i| {
            self.fp_pin_vreg[i] = vr[i];
            next_x -= 1;
            const x: u8 = @intCast(next_x);
            self.fp_pin_xmm[i] = x;
            self.fp_pin_mask |= @as(u16, 1) << @intCast(x);
        }
        // A web that does not fit below the pins is dropped rather than allowed to
        // squeeze the cache: the cache serves a loop's intermediates, and
        // evicting one of those to make room costs more than the web saves.
        while (keep + self.fp_web_count > FP_RESERVE_MAX) self.fpWebDropLast();
        for (0..self.fp_web_count) |w| {
            next_x -= 1;
            const x: u8 = @intCast(next_x);
            self.fp_web_reg[w] = x;
            self.fp_pin_mask |= @as(u16, 1) << @intCast(x);
        }
        return true;
    }

    /// Is a constant's home readable at the tail of every block that jumps into
    /// the pinned loop, which is where its load is going to be emitted?
    ///
    /// `vreg_start` and `vreg_end` are the allocator's live range for the value:
    /// the span of linearised positions in which the register or the slot it chose
    /// holds it. Covering every tail position with that span is the whole proof -
    /// the home has been written by then, and it has not been handed to somebody
    /// else yet. A constant with neither a register nor a slot is re-materialised
    /// from its immediate, which needs no home at all, but that spelling goes
    /// through rax and a pin load must not clobber a GPR at the end of a block,
    /// so it is left out.
    fn constHomeCovers(self: *const IRCodegen, ir_fn: *const IRFn, v: u16, preds: []const u16, base: []const u32) bool {
        if (self.vregPhys(v) == null and self.vreg_spill_slot[v] == 0) return false;
        for (preds) |p| {
            const cnt = ir_fn.blocks[p].inst_count;
            if (cnt == 0) return false;
            const tail = base[p] + cnt - 1;
            if (self.vreg_start[v] > tail or self.vreg_end[v] < tail) return false;
        }
        return true;
    }

    /// Does this vreg hold an f64? A copy carries no type of its own and a web
    /// has to be made of floating-point values only, so the answer comes from the
    /// operations around it: whatever an SSE arithmetic op produces, or whatever
    /// one of the ops the cache implements reads.
    fn isFpValueVreg(self: *const IRCodegen, ir_fn: *const IRFn, v: u16) bool {
        if (v == 0 or v >= MAX_VREGS) return false;
        if (self.vreg_const_known[v]) return false;
        if (self.fp_vreg[v]) return true;
        for (0..ir_fn.block_count) |b| {
            const blk = &ir_fn.blocks[b];
            for (blk.insts[0..blk.inst_count]) |inst| {
                if (isFpArithOp(inst.op) and inst.dest == v) return true;
                if (isFpCachedReadOp(inst.op) and (inst.src1 == v or inst.src2 == v)) return true;
            }
        }
        return false;
    }

    fn webHas(mem: []const u16, v: u16) bool {
        for (mem) |m| {
            if (m == v) return true;
        }
        return false;
    }

    /// Find the phi webs of the loop tryPinLoop is about to claim, and record for
    /// each the member whose home the entry load reads.
    ///
    /// A loop-carried variable reaches the emitter as several vregs tied together
    /// by the copies that lower it: the header phi, one value per arm, and the
    /// latch copy that carries the result round the back edge. Every one of those
    /// crossings is a GPR round trip today - the definition stores to the home and
    /// the next read loads it back - and that load sits on the dependency chain
    /// which sets the loop's pace, so removing it is worth more than removing the
    /// constant loads the pins remove. The stores stay, deliberately: with a home
    /// current at every point, an instruction the SSE path declines to serve, a
    /// read by an op the cache does not implement, and everything after the loop
    /// exits still find the right number there. That is what makes this safe
    /// without proving anything about the paths out of the loop.
    fn analyzeFpWebs(self: *IRCodegen, ir_fn: *const IRFn, lo: u16, hi: u16) void {
        self.fp_web_count = 0;
        @memset(&self.fp_vreg_web, NO_WEB);
        @memset(&self.fp_web_publish, false);
        if (!self.fp_web_on or !self.fp_xmm_cache_on) return;

        // The copies inside the interval are the edges of the webs.
        var ea: [FP_WEB_MAX_EDGES]u16 = undefined;
        var eb: [FP_WEB_MAX_EDGES]u16 = undefined;
        var ne: usize = 0;
        var bi: u16 = lo;
        while (bi <= hi) : (bi += 1) {
            const blk = &ir_fn.blocks[bi];
            for (blk.insts[0..blk.inst_count]) |inst| {
                if (inst.op != .copy) continue;
                const src = inst.src1;
                const dst = inst.dest;
                // A copy this analysis cannot place is a copy whose home it would
                // have to keep current, and a web that contains a value of some
                // other type would put a bit pattern in an SSE register. Either
                // way the whole loop is left alone rather than guessed at.
                if (src == 0 or dst == 0 or src >= MAX_VREGS or dst >= MAX_VREGS) return;
                if (!self.isFpValueVreg(ir_fn, src) or !self.isFpValueVreg(ir_fn, dst)) continue;
                if (ne == FP_WEB_MAX_EDGES) return;
                ea[ne] = src;
                eb[ne] = dst;
                ne += 1;
            }
        }
        if (ne == 0) return;

        // Merge the edges that share a vreg. Nothing here is subtle, it is a
        // union-find over at most FP_WEB_MAX_EDGES pairs, and any shape that does
        // not fit the arrays gives the loop up instead of being truncated.
        var wmem: [FP_WEB_CAND_MAX][FP_WEB_MAX_MEMBERS]u16 = undefined;
        var wcnt: [FP_WEB_CAND_MAX]usize = @splat(0);
        var wn: usize = 0;
        for (0..ne) |e| {
            var ws: usize = FP_WEB_CAND_MAX;
            var wd: usize = FP_WEB_CAND_MAX;
            for (0..wn) |w| {
                if (webHas(wmem[w][0..wcnt[w]], ea[e])) ws = w;
                if (webHas(wmem[w][0..wcnt[w]], eb[e])) wd = w;
            }
            if (ws == FP_WEB_CAND_MAX and wd == FP_WEB_CAND_MAX) {
                if (wn == FP_WEB_CAND_MAX) return;
                ws = wn;
                wn += 1;
                wmem[ws][0] = ea[e];
                wmem[ws][1] = eb[e];
                wcnt[ws] = 2;
            } else if (wd == FP_WEB_CAND_MAX) {
                if (wcnt[ws] == FP_WEB_MAX_MEMBERS) return;
                wmem[ws][wcnt[ws]] = eb[e];
                wcnt[ws] += 1;
            } else if (ws == FP_WEB_CAND_MAX) {
                if (wcnt[wd] == FP_WEB_MAX_MEMBERS) return;
                wmem[wd][wcnt[wd]] = ea[e];
                wcnt[wd] += 1;
            } else if (ws != wd) {
                if (wcnt[ws] + wcnt[wd] > FP_WEB_MAX_MEMBERS) return;
                for (wmem[wd][0..wcnt[wd]]) |m| {
                    if (webHas(wmem[ws][0..wcnt[ws]], m)) continue;
                    wmem[ws][wcnt[ws]] = m;
                    wcnt[ws] += 1;
                }
                wn -= 1;
                if (wd != wn) {
                    wmem[wd] = wmem[wn];
                    wcnt[wd] = wcnt[wn];
                }
            }
        }

        for (0..wn) |w| {
            if (self.fp_web_count == FP_WEB_MAX) break;
            const entry = self.fpWebEntry(ir_fn, lo, hi, wmem[w][0..wcnt[w]]) orelse continue;
            const k = self.fp_web_count;
            self.fp_web_entry[k] = entry;
            self.fp_web_nmem[k] = wcnt[w];
            for (wmem[w][0..wcnt[w]], 0..) |m, i| {
                self.fp_web_mem[k][i] = m;
                self.fp_vreg_web[m] = @intCast(k);
            }
            self.fp_web_count += 1;
        }
    }

    /// Validate one candidate web, mark which of its members have to keep their
    /// home current, and return the member whose home the entry load reads: the
    /// one that is also defined outside the interval, which is the variable's
    /// value coming in. A web with no such member is never initialised from
    /// outside the loop, and one with two is ambiguous about which of them the
    /// register should start with, so both are left alone.
    fn fpWebEntry(self: *IRCodegen, ir_fn: *const IRFn, lo: u16, hi: u16, mem: []const u16) ?u16 {
        if (mem.len < 2) return null;
        for (mem) |m| {
            if (m == 0 or m >= MAX_VREGS) return null;
            if (self.vreg_const_known[m] or self.vreg_fold_away[m]) return null;
            // The home is what the entry load reads, so a member without one
            // cannot take part even if nothing else would ever look at it.
            if (self.vregPhys(m) == null and self.vreg_spill_slot[m] == 0) return null;
            self.fp_web_publish[m] = false;
        }
        var entry: u16 = 0;
        var reads: usize = 0;
        for (0..ir_fn.block_count) |b| {
            const inside = (b >= lo and b <= hi);
            const blk = &ir_fn.blocks[b];
            for (blk.insts[0..blk.inst_count]) |inst| {
                const n_reads: usize = 2 + @as(usize, @min(inst.arg_count, inst.args.len));
                for (mem) |m| {
                    if (inst.dest == m) {
                        if (!inside) {
                            if (entry == 0) entry = m;
                            if (entry != m) return null;
                            continue;
                        }
                        // Inside the interval a member may only be written by an
                        // SSE arithmetic op, which the emitter redirects into the
                        // web's register, or by a copy from its own web, which
                        // needs no move at all. Anything else - a load, a select,
                        // a cast - would write the home behind the register's back
                        // and leave the loop computing with an older number.
                        if (isFpArithOp(inst.op)) continue;
                        if (inst.op == .copy and webHas(mem, inst.src1)) continue;
                        return null;
                    }
                    var is_read = false;
                    for (0..n_reads) |k| {
                        const v: u16 = switch (k) {
                            0 => inst.src1,
                            1 => inst.src2,
                            else => inst.args[k - 2],
                        };
                        if (v == m) is_read = true;
                    }
                    if (!is_read) continue;
                    if (!inside) {
                        // Read on a path that never sees the register.
                        self.fp_web_publish[m] = true;
                        continue;
                    }
                    reads += 1;
                    // A read the SSE path serves comes out of the register, and a
                    // copy into the same web does not read anything at all. Every
                    // other read goes to the home, so the home has to be written.
                    if (isFpCachedReadOp(inst.op)) continue;
                    if (inst.op == .copy and webHas(mem, inst.dest)) continue;
                    self.fp_web_publish[m] = true;
                }
            }
        }
        if (entry == 0 or reads == 0) return null;
        return entry;
    }

    /// Drop the last web, which is what happens when the pins and the webs
    /// together would leave the round-robin too little of the register file.
    fn fpWebDropLast(self: *IRCodegen) void {
        if (self.fp_web_count == 0) return;
        self.fp_web_count -= 1;
        for (self.fp_web_mem[self.fp_web_count][0..self.fp_web_nmem[self.fp_web_count]]) |m| {
            self.fp_vreg_web[m] = NO_WEB;
        }
    }

    fn fpWebOf(self: *const IRCodegen, v: u16) u8 {
        if (v == 0 or v >= MAX_VREGS) return NO_WEB;
        return self.fp_vreg_web[v];
    }

    /// The SSE register holding `v`'s web, while a block of the interval is being
    /// emitted. Outside the loop the reserved register holds nothing anybody may
    /// read and the value lives in its home like any other f64.
    fn fpWebRegHere(self: *const IRCodegen, v: u16) ?u8 {
        if (!self.fp_pin_active or self.fp_web_count == 0) return null;
        const w = self.fpWebOf(v);
        if (w == NO_WEB or w >= self.fp_web_count) return null;
        return self.fp_web_reg[w];
    }

    /// Write a web member's home from the register its web lives in, if anything
    /// outside the web's own SSE instructions reads that home.
    fn fpWebStoreHome(self: *IRCodegen, v: u16, x: u8) void {
        if (!self.fp_web_publish[v]) return;
        self.fpWebStoreHomeRaw(v, x);
    }

    fn fpWebStoreHomeRaw(self: *IRCodegen, v: u16, x: u8) void {
        if (self.vregPhys(v)) |phys| {
            self.movqXmmToGpr(phys, x);
            return;
        }
        const slot = self.vreg_spill_slot[v];
        if (slot > 0) self.movsdSlotFromXmm(slot, x);
    }

    /// A copy whose destination belongs to a web. When the source is a member of
    /// the same web the register already holds the value, so all that is left is
    /// the store to the destination's home - one instruction, exactly what the
    /// GPR copy would have cost, except that the read on the other side of the
    /// block boundary now costs nothing.
    fn fpWebCopy(self: *IRCodegen, inst: IRInst) bool {
        const dst = self.fpWebRegHere(inst.dest) orelse return false;
        const same_web = self.fpWebOf(inst.src1) == self.fpWebOf(inst.dest);
        if (!same_web and !self.fpLoadToXmm(inst.src1, dst, @as(u16, 1) << @intCast(dst))) {
            // The caller emits the GPR copy and then fpWebSyncAfterGpr, which
            // reads the home that copy has just written.
            return false;
        }
        self.fpWebStoreHome(inst.dest, dst);
        return true;
    }

    /// A GPR sequence is about to read this value's home, so the home has to be
    /// brought up to date first. Two mechanisms leave a value out of its home
    /// while the SSE path serves it: a loop web, whose stores the interval skips
    /// because nothing but the web's own instructions read them, and the f64
    /// cache, which never writes the home of a result the analysis proved
    /// private - for those the register is the only copy that exists.
    ///
    /// Both are sound only for as long as the emitter really does serve every
    /// read of the value, and that is decided per instruction, here: register
    /// pressure, a two-address shape, or a missing home makes it decline, and a
    /// declined op sends the caller down the GPR spelling that reads the home.
    /// Without this repair that read returns a number nobody ever stored. The
    /// analysis cannot see the case coming, because it classifies reads by opcode
    /// and every opcode involved is one the cache implements.
    ///
    /// This is the rare path - it runs only where the SSE emitter declined an
    /// instruction - and it is what lets the common path drop the store entirely.
    fn fpHomeRepair(self: *IRCodegen, v: u16) void {
        if (v == 0 or v >= MAX_VREGS) return;
        if (self.fpWebRegHere(v)) |x| {
            if (!self.fp_web_publish[v]) self.fpWebStoreHomeRaw(v, x);
            return;
        }
        // Only a private result needs this. A constant's home is materialised by
        // its own definition and an escaped result was written through when it
        // was published, and neither is ever changed in the register afterwards,
        // so their homes are already what the fallback expects - and keeping them
        // resident costs nothing.
        if (!self.fp_vreg[v] or self.fp_escaped[v]) return;
        if (self.fp_xmm[v] == NO_XMM) return;
        // Write back and release: the value is single-definition, so the register
        // and the home now hold the same number, and letting go of it costs the
        // next read a reload instead of leaving a stale home behind.
        self.fpCacheWriteBack(v);
    }

    /// A GPR sequence just wrote the home of a web member - a bailed-out
    /// arithmetic op, or a copy the register could not be brought into. The web's
    /// register has to follow the home, or the next read inside the loop would
    /// compute with the number from before the bail-out.
    fn fpWebSyncAfterGpr(self: *IRCodegen, v: u16) void {
        const x = self.fpWebRegHere(v) orelse return;
        _ = self.fpLoadHomeToXmm(v, x);
    }

    /// Enter the pins and the phi webs into the cache model without emitting
    /// anything: the loads already ran in a predecessor, or the back edge
    /// preserved them.
    fn fpPinsMarkResident(self: *IRCodegen) void {
        for (0..self.fp_pin_count) |i| {
            const v = self.fp_pin_vreg[i];
            self.fp_xmm[v] = self.fp_pin_xmm[i];
            self.fp_xmm_owner[self.fp_pin_xmm[i]] = v;
        }
        for (0..self.fp_web_count) |w| {
            const r = self.fp_web_reg[w];
            // Every member of the web points at the one register: they are the
            // same number at different points of the iteration, and a read of any
            // of them wants whatever the web holds now.
            for (self.fp_web_mem[w][0..self.fp_web_nmem[w]]) |m| {
                self.fp_xmm[m] = r;
            }
            self.fp_xmm_owner[r] = self.fp_web_mem[w][0];
        }
    }

    /// A pinned loop's loads go immediately before the terminator that jumps into
    /// it, so that every path into the loop carries them. Hooking the terminator
    /// rather than "the last instruction" matters: integer compare-and-branch
    /// fusion consumes the preceding instruction together with `.cond_jump`, so a
    /// block whose tail is `cmp; cond_jump` never reaches that last instruction
    /// through the ordinary path. Reloading on every entry also makes a clobber
    /// inside the loop merely slower, never wrong.
    fn fpEmitPinLoadsForTarget(self: *IRCodegen, bi: u16, target: u16) void {
        if (self.fpPinTargetInLoop(target)) self.fpEmitPinLoadsAt(bi);
    }

    /// A two-way branch enters the loop if either arm does; the arm that leaves
    /// it pays the loads as well, which costs instructions and nothing else,
    /// because every entry re-establishes the pins anyway.
    fn fpEmitPinLoadsForBranch(self: *IRCodegen, bi: u16, br: IRInst) void {
        if (self.fpPinTargetInLoop(br.target_block) or self.fpPinTargetInLoop(br.alt_block)) {
            self.fpEmitPinLoadsAt(bi);
        }
    }

    fn fpPinTargetInLoop(self: *const IRCodegen, target: u16) bool {
        if (self.fp_pin_lo == 0xFFFF or self.fp_pin_npreds == 0) return false;
        return target >= self.fp_pin_lo and target <= self.fp_pin_hi;
    }

    fn fpEmitPinLoadsAt(self: *IRCodegen, bi: u16) void {
        if (!self.isPinPred(bi)) return;
        self.fpCacheDropAll(0xFFFF, bi, true);
        self.fpEmitPinLoads();
    }

    /// The loads themselves, at the end of a block that jumps into the loop. A
    /// constant in a register is one `movq`, one in a slot is one `movsd`, and
    /// neither clobbers a GPR - which is why the re-materialised spelling is not
    /// eligible for a pin. A web is loaded the same way, from the home of the one
    /// member that is defined outside the loop, and from here on the loop reads
    /// the register instead of a home.
    fn fpEmitPinLoads(self: *IRCodegen) void {
        for (0..self.fp_pin_count) |i| {
            const v = self.fp_pin_vreg[i];
            const x = self.fp_pin_xmm[i];
            if (self.vregPhys(v)) |phys| {
                self.movqGprToXmm(x, phys);
            } else if (self.vreg_spill_slot[v] > 0) {
                self.movsdXmmFromSlot(x, self.vreg_spill_slot[v]);
            }
        }
        for (0..self.fp_web_count) |w| {
            _ = self.fpLoadHomeToXmm(self.fp_web_entry[w], self.fp_web_reg[w]);
        }
    }

    /// Is `bi` one of the blocks whose tail carries the pin loads?
    fn isPinPred(self: *const IRCodegen, bi: u16) bool {
        for (self.fp_pin_preds[0..self.fp_pin_npreds]) |p| {
            if (p == bi) return true;
        }
        return false;
    }

    /// Decide, once per function and after every other vreg analysis has run,
    /// which f64 values the cache may hold and which of them have to keep their
    /// GPR home current.
    fn analyzeFpCache(self: *IRCodegen, ir_fn: *const IRFn) void {
        const n_vregs: usize = @min(@as(usize, ir_fn.vreg_count) + 2, MAX_VREGS);
        @memset(self.fp_vreg[0..n_vregs], false);
        @memset(self.fp_escaped[0..n_vregs], false);
        @memset(self.fp_def_block[0..n_vregs], 0xFFFF);
        @memset(self.fp_store_last_use[0..n_vregs], false);
        @memset(self.fp_store_block[0..n_vregs], 0);
        @memset(self.fp_block_has_call[0..ir_fn.block_count], false);
        self.fpCacheReset(n_vregs);
        if (!self.fp_xmm_cache_on) return;

        // Mark blocks that contain a call-clobbering op. A call's codegen uses
        // raw SSE registers outside the cache machinery, so the registers are
        // physically clobbered even though the call-site drop clears the
        // mappings. Preserving a mapping across such a boundary would resurrect
        // a stale register.
        for (0..ir_fn.block_count) |bi| {
            const blk = &ir_fn.blocks[bi];
            for (0..blk.inst_count) |ii| {
                if (isCallClobberingOp(blk.insts[ii].op)) {
                    self.fp_block_has_call[bi] = true;
                    break;
                }
            }
        }

        // Pass 1: the f64 producers, and how often each one is defined.
        for (0..ir_fn.block_count) |bi| {
            const blk = &ir_fn.blocks[bi];
            for (0..blk.inst_count) |ii| {
                const inst = blk.insts[ii];
                if (!isFpArithOp(inst.op)) continue;
                const d = inst.dest;
                if (d == 0 or d >= n_vregs) continue;
                // Exactly one definition, counted over *every* op and not just
                // the floating-point ones. A vreg also written by a `copy` -
                // which is what phi lowering and a loop-carried variable leave
                // behind - reaches its GPR home through a plain register move
                // that the cache never sees, so its cached value would outlive
                // the write that invalidated it.
                if (self.vreg_def_cnt[d] != 1) continue;
                if (self.fp_vreg[d]) {
                    self.fp_escaped[d] = true;
                    continue;
                }
                self.fp_vreg[d] = true;
                self.fp_def_block[d] = @intCast(bi);
            }
        }

        // Pass 2: every read. A read the cache does not implement escapes the
        // vreg, and so does an implemented read from another block, because
        // carrying the value there would mean trusting a path this analysis does
        // not model; the GPR home is what makes that safe.
        for (0..ir_fn.block_count) |bi| {
            const blk = &ir_fn.blocks[bi];
            for (0..blk.inst_count) |ii| {
                const inst = blk.insts[ii];
                const cached_read = isFpCachedReadOp(inst.op);
                const n_reads: usize = 2 + @as(usize, @min(inst.arg_count, inst.args.len));
                for (0..n_reads) |k| {
                    const v: u16 = switch (k) {
                        0 => inst.src1,
                        1 => inst.src2,
                        else => inst.args[k - 2],
                    };
                    if (v == 0 or v >= n_vregs) continue;
                    if (!self.fp_vreg[v]) continue;
                    if (!cached_read or self.fp_def_block[v] != @as(u16, @intCast(bi))) {
                        self.fp_escaped[v] = true;
                    }
                }
            }
        }

        // Pass 3: whatever touches a vreg behind the cache's back.
        for (0..n_vregs) |v| {
            if (!self.fp_vreg[v]) continue;
            const vu: u16 = @intCast(v);
            // Live across a call: the cache is emptied there without writing
            // anything back, so the home has to carry the value.
            if (self.vreg_crosses_call[vu]) self.fp_escaped[vu] = true;
            // Folded into an addressing mode: no definition is emitted at all.
            if (self.vreg_fold_away[vu]) self.fp_escaped[vu] = true;
            // An abs fusion reads its operand through the GPR path.
            if (self.vreg_abs_alias[vu] != 0) self.fp_escaped[vu] = true;
        }
        for (0..n_vregs) |i| {
            const src = self.vreg_abs_alias[i];
            if (src != 0 and src < n_vregs and self.fp_vreg[src]) self.fp_escaped[src] = true;
        }
        // Parameters reach their home from the prologue, not from the cache.
        for (0..@min(@as(usize, ir_fn.param_count), self.param_target_vreg.len)) |pi| {
            const pv = self.param_target_vreg[pi];
            if (pv != 0 and pv < n_vregs) self.fp_escaped[pv] = true;
        }

        // A store in a loop is one static read but may be reached again after a
        // back edge. A cached value defined in another block can then have lost
        // its home on the first trip through the store, while a later trip still
        // executes the same direct-XMM store instruction. Keep the optimization
        // for same-block definitions (re-executed before their store each time),
        // but mark loop blocks so cross-block last-use stores stay write-through.
        var block_in_loop: [ir_mod.MAX_BLOCKS_PER_FN]bool = undefined;
        @memset(block_in_loop[0..ir_fn.block_count], false);
        for (0..ir_fn.block_count) |bi| {
            const blk = &ir_fn.blocks[bi];
            if (blk.inst_count == 0) continue;
            const term = blk.insts[blk.inst_count - 1];
            var back_targets: [2]u16 = .{ 0xFFFF, 0xFFFF };
            if (term.op == .jump and term.target_block <= bi) back_targets[0] = term.target_block;
            if (term.op == .cond_jump) {
                if (term.target_block <= bi) back_targets[0] = term.target_block;
                if (term.alt_block <= bi) back_targets[1] = term.alt_block;
            }
            for (back_targets) |bt| {
                if (bt == 0xFFFF or bt >= ir_fn.block_count) continue;
                var lb: u32 = bt;
                while (lb <= bi) : (lb += 1) block_in_loop[lb] = true;
            }
        }

        // Pass 4: a cached f64 whose *last* read is a memory store can be stored
        // straight out of its SSE register, provided no call sits between the
        // definition and the store. fpPublish then skips the GPR write-through
        // and the store emits one movq-to-memory instead of the round trip. The
        // definition and the store need not be in the same block: a fall-through
        // that carries no call leaves the SSE register physically untouched, and
        // the block-boundary drop preserves the mapping for exactly these vregs
        // whose store sits in the block being entered. Soundness: if the
        // register is evicted before the store, fpCacheWriteBack writes the
        // (escaped) vreg's home, so the store's GPR fallback reads a current
        // value either way.
        var last_blk: [MAX_VREGS]u16 = @splat(0);
        var last_is_store: [MAX_VREGS]bool = @splat(false);
        for (0..ir_fn.block_count) |bi| {
            const blk = &ir_fn.blocks[bi];
            for (0..blk.inst_count) |ii| {
                const inst = blk.insts[ii];
                const is_store = inst.op == .deref_store or inst.op == .field_store;
                const n_reads: usize = 2 + @as(usize, @min(inst.arg_count, inst.args.len));
                for (0..n_reads) |k| {
                    const v: u16 = switch (k) {
                        0 => inst.src1,
                        1 => inst.src2,
                        else => inst.args[k - 2],
                    };
                    if (v == 0 or v >= n_vregs) continue;
                    last_blk[v] = @intCast(bi);
                    last_is_store[v] = is_store and k == 1; // k==1 is src2, the stored value
                }
            }
        }
        for (0..n_vregs) |v| {
            if (!self.fp_vreg[v]) continue;
            if (!last_is_store[v]) continue;
            if (self.vreg_crosses_call[v]) continue;
            if (self.vreg_fold_away[v]) continue;
            if (self.vreg_abs_alias[v] != 0) continue;
            if (block_in_loop[last_blk[v]] and self.fp_def_block[v] != last_blk[v]) continue;
            self.fp_store_last_use[v] = true;
            self.fp_store_block[v] = last_blk[v];
        }
    }

    // ═══════════════════════════════════════════════════════════
    // Compilation entry point & _start + ABI epilogues
    // ═══════════════════════════════════════════════════════════

    pub fn compile(self: *IRCodegen) void {
        if (@as(usize, self.ir.fn_count) > self.fns.len) {
            self.overflowed = true;
            return;
        }
        for (0..self.ir.fn_count) |i| {
            const f = &self.ir.fns[i];
            self.fns[i] = .{
                .name_start = f.name_start,
                .name_len = f.name_len,
                .source_id = f.source_id,
                .ir_fn_idx = @intCast(i),
                .param_count = f.param_count,
                .code_offset = 0,
                .param_store_offset = 0,
            };
        }
        self.fn_count = self.ir.fn_count;

        // Reserve rodata for the SHA-256 round-constant table K (64 x u32,
        // little-endian), 8-byte aligned, BEFORE any user function is compiled
        // so @sha256 call sites can emit `lea rcx, [rip + K]`. The blob routine
        // that consumes it is emitted later with the other runtime routines.
        {
            const k_aligned = (@as(usize, self.rodata_len) + 7) & ~@as(usize, 7);
            while (@as(usize, self.rodata_len) < k_aligned) {
                self.rodata[self.rodata_len] = 0;
                self.rodata_len += 1;
            }
            self.sha256_k_rodata_off = self.rodata_len;
            if (@as(usize, self.rodata_len) + 4 * sha256_blob.sha256_k.len > self.rodata.len) {
                self.overflowed = true;
            } else {
                for (sha256_blob.sha256_k) |k| {
                    std.mem.writeInt(u32, self.rodata[@as(usize, self.rodata_len)..][0..4], k, .little);
                    self.rodata_len += 4;
                }
            }
        }

        self.uses_exp_sum = false;
        for (0..self.ir.fn_count) |scan_i| {
            const scan_fn = &self.ir.fns[scan_i];
            for (0..scan_fn.block_count) |scan_bi| {
                const scan_b = &scan_fn.blocks[scan_bi];
                for (0..scan_b.inst_count) |scan_ii| {
                    if (scan_b.insts[scan_ii].op == .call_vec_exp_sum) {
                        self.uses_exp_sum = true;
                        break;
                    }
                }
                if (self.uses_exp_sum) break;
            }
            if (self.uses_exp_sum) break;
        }
        if (self.uses_exp_sum) {
            const aligned = (@as(usize, self.rodata_len) + 7) & ~@as(usize, 7);
            while (@as(usize, self.rodata_len) < aligned) {
                self.rodata[self.rodata_len] = 0;
                self.rodata_len += 1;
            }
            self.exp_sum_consts_rodata_off = self.rodata_len;
            const byte_count = EXP_SUM_CONSTANTS.len * @sizeOf(u64);
            if (byte_count > self.rodata.len - @as(usize, self.rodata_len)) {
                self.overflowed = true;
            } else {
                for (EXP_SUM_CONSTANTS) |value| {
                    std.mem.writeInt(u64, self.rodata[@as(usize, self.rodata_len)..][0..8], value, .little);
                    self.rodata_len += 8;
                }
            }
        }

        // Does anything in the module actually pop a bit count? The guard below
        // costs one CPUID at process start, which is nothing next to the work a
        // program does, but there is no reason to charge it to binaries that
        // never use the instruction.
        self.uses_popcount = false;
        for (0..self.ir.fn_count) |scan_i| {
            const scan_fn = &self.ir.fns[scan_i];
            for (0..scan_fn.block_count) |scan_bi| {
                const scan_b = &scan_fn.blocks[scan_bi];
                for (0..scan_b.inst_count) |scan_ii| {
                    if (scan_b.insts[scan_ii].op == .call_popcount) {
                        self.uses_popcount = true;
                        break;
                    }
                    if (scan_b.insts[scan_ii].op == .gemm_f64) {
                        self.uses_gemm_f64 = true;
                    }
                    if (scan_b.insts[scan_ii].op == .call_vnni_dot) {
                        self.uses_vnni_dot = true;
                    }
                    if (scan_b.insts[scan_ii].op == .ce_head_f64) {
                        self.uses_ce_head_f64 = true;
                    }
                    if (scan_b.insts[scan_ii].op == .swiglu_fwd_f64) self.uses_swiglu_fwd = true;
                    if (scan_b.insts[scan_ii].op == .swiglu_bwd_f64) self.uses_swiglu_bwd = true;
                    if (scan_b.insts[scan_ii].op == .dwconv1d_fwd_f64) self.uses_dwconv1d_fwd = true;
                    if (scan_b.insts[scan_ii].op == .dwconv1d_bwd_f64) self.uses_dwconv1d_bwd = true;
                    if (scan_b.insts[scan_ii].op == .win_attn_fwd_f64) self.uses_win_attn_fwd = true;
                    if (scan_b.insts[scan_ii].op == .win_attn_bwd_f64) self.uses_win_attn_bwd = true;
                }
                if (self.uses_popcount) break;
            }
            if (self.uses_popcount) break;
        }

        self.uses_simd_dispatch = false;
        if (self.cpu_simd_dispatch) {
            for (0..self.ir.fn_count) |scan_i| {
                const scan_fn = &self.ir.fns[scan_i];
                for (0..scan_fn.block_count) |scan_bi| {
                    const scan_b = &scan_fn.blocks[scan_bi];
                    for (0..scan_b.inst_count) |scan_ii| {
                        const inst = scan_b.insts[scan_ii];
                        if (inst.op == .call_vec_axpy or inst.op == .call_vec_exp_sum or (inst.op == .call_vec_dot and inst.imm == 1)) {
                            self.uses_simd_dispatch = true;
                        }
                    }
                }
            }
        }
        self.emitStartStub();
        self.text_user_start = self.code_len;

        var compiled: [ir_mod.MAX_FNS]bool = @splat(false);
        for (0..self.fn_count) |i| {
            if (eql(self.irFnName(@intCast(i)), "main")) {
                self.compileFn(@intCast(i));
                compiled[i] = true;
                break;
            }
        }
        for (0..self.fn_count) |i| {
            if (!compiled[i]) self.compileFn(@intCast(i));
        }

        self.text_user_end = self.code_len;

        if (self.overflowed) return;
        self.emitPrintIntRoutine();
        self.emitAllocRoutines();
        self.emitRegisterRegionRoutine();
        self.emitUnregisterRegionRoutine();
        self.emitArrayRoutines();
        self.emitSplitRoutine();
        self.emitFloatRoutines();
        self.emitMapRoutines();
        self.emitChanRoutines();
        self.emitAssertFailRoutine();
        if (self.uses_gemm_f64) self.emitGemmBlobRoutine();
        if (self.uses_vnni_dot) self.emitVnniDotBlobRoutine();
        if (self.uses_ce_head_f64) self.emitCeHeadBlobRoutine();
        if (self.uses_swiglu_fwd) self.emitSwigluFwdBlobRoutine();
        if (self.uses_swiglu_bwd) self.emitSwigluBwdBlobRoutine();
        if (self.uses_dwconv1d_fwd) self.emitDwconv1dFwdBlobRoutine();
        if (self.uses_dwconv1d_bwd) self.emitDwconv1dBwdBlobRoutine();
        if (self.uses_win_attn_fwd) self.emitWinAttnFwdBlobRoutine();
        if (self.uses_win_attn_bwd) self.emitWinAttnBwdBlobRoutine();
        self.reserveCfiTable();
        self.emitCfiRoutine();

        // Every deferred cold pointer-check body in the module is flushed here,
        // once, at the very end of .text. Flushing per function would let the
        // bodies push the next function's hot loops to a different alignment,
        // which measured as a 0.92x regression on 11_kmeans while the loop body
        // itself got 14 instructions shorter.
        if (self.overflowed) return;
        self.emitDeferredPtrCold(false);
        if (self.overflowed) return;

        self.relaxAndPatch();
    }

    /// Fail-closed host-CPU requirement check, emitted at the top of _start
    /// before anything else runs.
    ///
    /// SECURITY / correctness: this is what makes emitting a host-specific
    /// instruction safe. Without it a binary built on a POPCNT-capable machine
    /// and copied to an older one dies with #UD -- an unexplainable SIGILL with
    /// no diagnostic, indistinguishable from corruption. With it the program
    /// states the exact unmet requirement on stderr and exits non-zero before
    /// executing a single user instruction. The check is one CPUID at process
    /// start; the hot loops carry nothing, which is the whole point of resolving
    /// the dispatch at compile time instead of branching per call.
    ///
    /// The message lives in .rodata (addressed RIP-relative through the reloc
    /// API, so the instruction-shrink pass keeps it correct) and reuses the
    /// existing 8-byte-header string table.
    fn emitCpuFeatureGuard(self: *IRCodegen) void {
        // mov eax, 1 ; xor ecx, ecx ; cpuid
        self.emit8(0xB8);
        self.emit32(1);
        self.emit8(0x31);
        self.emit8(0xC9);
        self.emit8(0x0F);
        self.emit8(0xA2);
        // test ecx, 1<<23 (POPCNT)
        self.emit8(0xF7);
        self.emit8(0xC1);
        self.emit32(1 << 23);
        const j_ok = self.emitJccReloc(0x5, .code_offset, 0, 0); // jnz ok

        const msg = "lir: fatal: this binary uses the POPCNT instruction (x86-64, SSE4.2 era)\n" ++
            "lir: fatal: this CPU does not report it. Rebuild with --cpu=baseline for a\n" ++
            "lir: fatal: portable software popcount, or with --emit-c for portable C11.\n";
        const si = self.addString(msg);
        if (self.overflowed) return;
        const msg_off: u32 = self.string_offsets[si] + 8; // skip the u64 length header
        const msg_len: u32 = self.string_lens[si];
        self.leaRipRodataOffset(6, msg_off); // lea rsi, [rip + msg]
        self.emit8(0xBA);
        self.emit32(msg_len); // mov edx, len
        self.emit8(0xB8);
        self.emit32(1); // mov eax, 1  (SYS_write)
        self.emit8(0xBF);
        self.emit32(2); // mov edi, 2  (stderr)
        self.emit8(0x0F);
        self.emit8(0x05); // syscall
        self.emit8(0xB8);
        self.emit32(60); // mov eax, 60 (SYS_exit)
        self.emit8(0xBF);
        self.emit32(2); // mov edi, 2  (distinct status: unmet CPU requirement)
        self.emit8(0x0F);
        self.emit8(0x05); // syscall

        self.relocs[j_ok].target_id = self.code_len;
    }

    /// Detect AVX2, FMA3, and OS-managed YMM state once. The zero-initialized
    /// flags remain false on unsupported CPUs/OSes; generated vector ops then
    /// take an AVX-512F, AVX2-only, or SSE2 path as appropriate. XGETBV is
    /// legal only after OSXSAVE.
    fn emitAvx2Detection(self: *IRCodegen) void {
        self.emit8(0x31);
        self.emit8(0xC0); // xor eax,eax
        self.emit8(0x0F);
        self.emit8(0xA2); // cpuid, maximum leaf
        self.emit8(0x83);
        self.emit8(0xF8);
        self.emit8(0x07); // cmp eax,7
        const no_leaf = self.emitJccReloc(0x2, .code_offset, 0, 0);
        self.emit8(0xB8);
        self.emit32(1);
        self.emit8(0x31);
        self.emit8(0xC9); // xor ecx,ecx
        self.emit8(0x0F);
        self.emit8(0xA2);
        self.emit8(0x81);
        self.emit8(0xE1);
        self.emit32((1 << 27) | (1 << 28));
        self.emit8(0x81);
        self.emit8(0xF9);
        self.emit32((1 << 27) | (1 << 28));
        const no_avx_os = self.emitJccReloc(0x5, .code_offset, 0, 0);
        self.emit8(0x31);
        self.emit8(0xC9); // xgetbv: xcr0
        self.emit8(0x0F);
        self.emit8(0x01);
        self.emit8(0xD0);
        self.emit8(0x83);
        self.emit8(0xE0);
        self.emit8(0x06);
        self.emit8(0x83);
        self.emit8(0xF8);
        self.emit8(0x06);
        const no_ymm = self.emitJccReloc(0x5, .code_offset, 0, 0);
        self.emit8(0xB8);
        self.emit32(7);
        self.emit8(0x31);
        self.emit8(0xC9);
        self.emit8(0x0F);
        self.emit8(0xA2);
        self.emit8(0xF7);
        self.emit8(0xC3);
        self.emit32(1 << 5); // AVX2
        const no_avx2 = self.emitJccReloc(0x4, .code_offset, 0, 0);
        self.emit8(0xC6);
        self.emit8(0x04);
        self.emit8(0x25);
        self.emit32(@intCast(DATA_VADDR + 0xB8));
        self.emit8(1); // AVX2 + OS-enabled YMM state

        // FMA is an independent CPUID feature. The FMA flag is only set after
        // AVX2 and OS YMM-state checks have already succeeded, so a guarded
        // FMA instruction can never execute on an unsupported CPU or OS.
        self.emit8(0xB8);
        self.emit32(1);
        self.emit8(0x31);
        self.emit8(0xC9);
        self.emit8(0x0F);
        self.emit8(0xA2); // cpuid leaf 1
        self.emit8(0xF7);
        self.emit8(0xC1);
        self.emit32(1 << 12); // FMA3: leaf 1 ECX bit 12
        const no_fma = self.emitJccReloc(0x4, .code_offset, 0, 0);
        self.emit8(0xC6);
        self.emit8(0x04);
        self.emit8(0x25);
        self.emit32(@intCast(DATA_VADDR + 0xB9));
        self.emit8(1);

        self.relocs[no_leaf].target_id = self.code_len;
        self.relocs[no_avx_os].target_id = self.code_len;
        self.relocs[no_ymm].target_id = self.code_len;
        self.relocs[no_avx2].target_id = self.code_len;
        self.relocs[no_fma].target_id = self.code_len;
    }

    /// Detect AVX-512F and OS-managed opmask/ZMM state once at startup.
    /// The `AVX512F` flag is usable only when XCR0 enables XMM, YMM, opmask,
    /// ZMM_hi256, and hi16_ZMM (bits 1, 2, 5, 6, and 7). Every ZMM instruction
    /// is behind this fail-closed flag; CPUs and OSes without the full state
    /// continue through AVX2 or SSE2.
    fn emitAvx512Detection(self: *IRCodegen) void {
        self.emitBytes(&[_]u8{ 0x31, 0xC0 }); // xor eax,eax
        self.emitBytes(&[_]u8{ 0x0F, 0xA2 }); // cpuid, maximum leaf
        self.emitBytes(&[_]u8{ 0x83, 0xF8, 0x07 }); // cmp eax,7
        const no_leaf = self.emitJccReloc(0x2, .code_offset, 0, 0); // jb done

        self.emitBytes(&[_]u8{ 0xB8, 1, 0, 0, 0 }); // mov eax,1
        self.emitBytes(&[_]u8{ 0x31, 0xC9 }); // xor ecx,ecx
        self.emitBytes(&[_]u8{ 0x0F, 0xA2 }); // cpuid, leaf 1
        self.emitBytes(&[_]u8{ 0x81, 0xE1 });
        self.emit32((1 << 27) | (1 << 28)); // and ecx, OSXSAVE | AVX
        self.emitBytes(&[_]u8{ 0x81, 0xF9 });
        self.emit32((1 << 27) | (1 << 28)); // cmp ecx, OSXSAVE | AVX
        const no_avx_os = self.emitJccReloc(0x5, .code_offset, 0, 0); // jnz done

        self.emitBytes(&[_]u8{ 0x31, 0xC9 }); // xor ecx,ecx
        self.emitBytes(&[_]u8{ 0x0F, 0x01, 0xD0 }); // xgetbv: xcr0
        self.emitBytes(&[_]u8{0x25});
        self.emit32(0xE6); // and eax, XMM | YMM | opmask | ZMM_hi256 | hi16_ZMM
        self.emitBytes(&[_]u8{0x3D});
        self.emit32(0xE6); // cmp eax, all required state bits
        const no_zmm_state = self.emitJccReloc(0x5, .code_offset, 0, 0); // jnz done

        self.emitBytes(&[_]u8{ 0xB8, 7, 0, 0, 0 }); // mov eax,7
        self.emitBytes(&[_]u8{ 0x31, 0xC9 }); // xor ecx,ecx
        self.emitBytes(&[_]u8{ 0x0F, 0xA2 }); // cpuid, leaf 7 subleaf 0
        self.emitBytes(&[_]u8{ 0xF7, 0xC3 });
        self.emit32(1 << 16); // test ebx, AVX512F
        const no_avx512f = self.emitJccReloc(0x4, .code_offset, 0, 0); // jz done

        self.emitBytes(&[_]u8{ 0xC6, 0x04, 0x25 });
        self.emit32(@intCast(DATA_VADDR + 0xBA));
        self.emit8(1); // AVX512F + OS-enabled opmask/ZMM state

        const done = self.code_len;
        self.relocs[no_leaf].target_id = done;
        self.relocs[no_avx_os].target_id = done;
        self.relocs[no_zmm_state].target_id = done;
        self.relocs[no_avx512f].target_id = done;
    }

    fn emitStartStub(self: *IRCodegen) void {
        if (self.uses_simd_dispatch) {
            self.emitAvx2Detection();
            self.emitAvx512Detection();
        }
        // CPUID clobbers eax/ecx/edx, and nothing has been computed yet, so the
        // guard goes first; the argc load below re-establishes rax.
        if (self.cpu_popcnt and self.uses_popcount) self.emitCpuFeatureGuard();
        self.emit8(0x48);
        self.emit8(0x8B);
        self.emit8(0x04);
        self.emit8(0x24); // mov rax, [rsp] (argc)
        self.mov64imm(1, DATA_VADDR);
        self.emit8(0x48);
        self.emit8(0x89);
        self.emit8(0x01); // mov [rcx], rax
        self.emit8(0x48);
        self.emit8(0x8D);
        self.emit8(0x54);
        self.emit8(0xC4);
        self.emit8(0x10); // lea rdx, [rsp + rax*8 + 16] (envp)
        self.emit8(0x48);
        self.emit8(0x89);
        self.emit8(0x51);
        self.emit8(0x68); // mov [rcx + 0x68], rdx
        self.emit8(0x48);
        self.emit8(0x8D);
        self.emit8(0x44);
        self.emit8(0x24);
        self.emit8(0x08); // lea rax, [rsp+8]
        self.emit8(0x48);
        self.emit8(0x89);
        self.emit8(0x41);
        self.emit8(0x08); // mov [rcx+8], rax
        self.emit8(0x48);
        self.emit8(0x83);
        self.emit8(0xE4);
        self.emit8(0xF0); // and rsp, -16

        // Seed per-process cryptographic secrets ([DATA_VADDR+0x70]=heap_secret,
        // [DATA_VADDR+0x78]=stack_canary) from the kernel CSPRNG via
        // getrandom(2), the same source the @random_u64 builtin uses.
        //
        // SECURITY (docs/CRITICAL_ISSUES_6.md issue #3): this used to be
        // rdtsc ^ rsp with a constant 0x0102030405060700 fallback canary —
        // boot-time TSC values are guessable by any local attacker, which
        // contradicted the documented "CSPRNG-seeded canaries" guarantee.
        // There is deliberately no weak fallback: EINTR retries, and any
        // error, short read, or degenerate zero canary is fail-closed (ud2).
        self.subRspImm(32); // 16-byte CSPRNG buffer at [rsp]; rsp stays 16-aligned
        self.emit8(0x48);
        self.emit8(0x89);
        self.emit8(0xE7); // mov rdi, rsp
        self.mov64imm(6, 16); // rsi = 16
        const gr_loop = self.code_len;
        self.xorReg(2, 2); // rdx = flags 0
        self.mov64imm(0, 318); // SYS_getrandom
        self.syscallInst();
        self.emitCmpRegImm32(0, -4); // -EINTR
        _ = self.emitJccReloc(0x4, .code_offset, gr_loop, 0); // je gr_loop (retry)
        self.emitCmpRegImm32(0, 16); // anything but a full read is fatal
        const gr_full = self.emitJccReloc(0x4, .code_offset, 0, 0); // je gr_full
        self.emit8(0x0F);
        self.emit8(0x0B); // ud2 (no CSPRNG, no boot)
        self.relocs[gr_full].target_id = self.code_len;
        self.mov64imm(1, DATA_VADDR); // the syscall clobbered rcx
        self.emit8(0x4C);
        self.emit8(0x8B);
        self.emit8(0x04);
        self.emit8(0x24); // mov r8, [rsp]
        self.emitAluRegImm32(4, 8, -8); // and r8, -8 — INVARIANT: the low 3 bits of heap_secret
        // must be zero because slab headers encode the size class in bits 0..2
        // of (LIVE_SLAB_BASE ^ heap_secret) | class; __lir_free re-derives the
        // class by XORing the same mask back out. A degenerate all-zero secret
        // would make every header constant, so fail closed instead.
        self.emit8(0x4D);
        self.emit8(0x85);
        self.emit8(0xC0); // test r8, r8
        const sec_nz = self.emitJccReloc(0x5, .code_offset, 0, 0); // jnz sec_ok
        self.emit8(0x0F);
        self.emit8(0x0B); // ud2 (fail closed; no weak fallback secret)
        self.relocs[sec_nz].target_id = self.code_len;
        self.emit8(0x4C);
        self.emit8(0x89);
        self.emit8(0x41);
        self.emit8(0x70); // mov [rcx + 0x70], r8
        self.emit8(0x4C);
        self.emit8(0x8B);
        self.emit8(0x4C);
        self.emit8(0x24);
        self.emit8(0x08); // mov r9, [rsp + 8]
        self.emitAluRegImm32(4, 9, -256); // and r9, ~0xFF — keep a NUL low byte so runaway string writes trip on it (glibc-style canary)
        self.emit8(0x4D);
        self.emit8(0x85);
        self.emit8(0xC9); // test r9, r9
        const can_nz = self.emitJccReloc(0x5, .code_offset, 0, 0); // jnz can_ok
        self.emit8(0x0F);
        self.emit8(0x0B); // ud2 (fail closed; no constant fallback canary)
        self.relocs[can_nz].target_id = self.code_len;
        self.emit8(0x4C);
        self.emit8(0x89);
        self.emit8(0x49);
        self.emit8(0x78); // mov [rcx + 0x78], r9
        // Scrub the CSPRNG buffer off the stack before main() can observe it.
        self.emit8(0x48);
        self.emit8(0xC7);
        self.emit8(0x04);
        self.emit8(0x24);
        self.emit32(0); // mov qword [rsp], 0
        self.emit8(0x48);
        self.emit8(0xC7);
        self.emit8(0x44);
        self.emit8(0x24);
        self.emit8(0x08);
        self.emit32(0); // mov qword [rsp + 8], 0
        self.addRspImm(32);
        // Initialize heap_min ([DATA_VADDR + 0x88]) = -1 and the four inline
        // chunk-cache entries' low bounds ([0xC0], [0xD0], [0xE0], [0xF0]) = -1.
        // The high bounds ([0xC8], [0xD8], [0xE8], [0xF8]) are already 0 from the
        // zero-filled data page, so (lo=-1, hi=0) makes every entry invalid: any
        // pointer is `jb` the -1 low bound, so a fresh cache always misses into
        // the verifier. The cache was single-entry ([0xC0]); it is now four
        // entries so loops alternating between up to four live chunks stop
        // thrashing into the full heap verifier (see emitPtrColdBody).
        self.emit8(0x48);
        self.emit8(0xC7);
        self.emit8(0x81);
        self.emit32(0x88);
        self.emit32(0xFFFFFFFF);
        self.emit8(0x48);
        self.emit8(0xC7);
        self.emit8(0x81);
        self.emit32(0xC0);
        self.emit32(0xFFFFFFFF);
        self.emit8(0x48);
        self.emit8(0xC7);
        self.emit8(0x81);
        self.emit32(0xD0);
        self.emit32(0xFFFFFFFF);
        self.emit8(0x48);
        self.emit8(0xC7);
        self.emit8(0x81);
        self.emit32(0xE0);
        self.emit32(0xFFFFFFFF);
        self.emit8(0x48);
        self.emit8(0xC7);
        self.emit8(0x81);
        self.emit32(0xF0);
        self.emit32(0xFFFFFFFF);

        self.xorReg(0, 0);
        self.xorReg(1, 1);
        self.xorReg(2, 2);
        self.xorReg(3, 3);
        self.xorReg(6, 6);
        self.xorReg(7, 7);
        self.xorReg(8, 8); // held heap_secret material
        self.xorReg(9, 9); // held stack canary material
        self.xorReg(12, 12);

        if (self.findFn("main")) |main_fi| {
            self.emitCallReloc(.fn_call, main_fi);
            self.movRegReg(7, 0);
        } else {
            self.xorReg(7, 7);
        }
        self.mov64imm(0, 60);
        self.syscallInst();
    }

    fn irFnName(self: *const IRCodegen, idx: u32) []const u8 {
        const f = &self.ir.fns[idx];
        const s = self.ir.sourceFor(f.source_id, self.src);
        if (@as(usize, f.name_start) + @as(usize, f.name_len) <= s.len) {
            return s[f.name_start..][0..f.name_len];
        }
        return "";
    }

    fn irFnNameByStr(self: *const IRCodegen, start: u32, len: u32, sid: u16) []const u8 {
        const s = self.ir.sourceFor(sid, self.src);
        if (@as(usize, start) + @as(usize, len) <= s.len) {
            return s[start..][0..len];
        }
        return "";
    }

    fn emitEpilogueReturn(self: *IRCodegen) void {
        if (self.cur_frame_active) {
            if (self.cur_canary_active) {
                self.mov64imm(11, DATA_VADDR + 0x78);
                self.emit8(0x4D);
                self.emit8(0x8B);
                self.emit8(0x1B); // mov r11, [r11]
                self.emit8(0x4C);
                self.emit8(0x3B);
                self.emit8(0x5D);
                self.emit8(0xF8); // cmp r11, [rbp - 8]
                self.emit8(0x74);
                self.emit8(0x02); // je +2
                self.emit8(0x0F);
                self.emit8(0x0B); // ud2 (stack buffer overflow detected)
                self.emit8(0x45);
                self.emit8(0x31);
                self.emit8(0xDB); // xor r11d, r11d
                self.emit8(0x48);
                self.emit8(0xC7);
                self.emit8(0x45);
                self.emit8(0xF8);
                self.emit32(0); // mov qword [rbp - 8], 0
            }
            const data_slots = self.cur_total_locals + self.cur_num_spills;
            var k: u32 = 0;
            while (k < self.cur_callee_count) : (k += 1) {
                const slot = data_slots + 1 + k;
                self.loadSlotToReg(self.cur_callee_regs[k], slot);
            }
            self.emit8(0x48);
            self.emit8(0x89);
            self.emit8(0xEC); // mov rsp, rbp
            self.emit8(0x5D); // pop rbp
            self.emit8(0xC3); // ret
        } else {
            self.addRspImm(self.cur_stack_adj);
            var k: u32 = self.cur_callee_count;
            while (k > 0) {
                k -= 1;
                self.popReg(self.cur_callee_regs[k]);
            }
            self.emit8(0xC3); // ret
        }
    }

    fn detectEntryRegOnlyParams(self: *IRCodegen, ir_fn: *const IRFn) bool {
        @memset(&self.param_reg_only, false);
        @memset(&self.param_target_vreg, 0);
        @memset(&self.param_load_skip, false);

        // Track slot accesses across the whole function
        var non_entry_load_cnt: [8]u32 = @splat(0);
        var entry_load_cnt: [8]u32 = @splat(0);
        var slot_written_or_addr: [8]bool = @splat(false);
        var other_slot_used = false;
        var has_calls = false;

        var b0_entry_limit: usize = 0;
        if (ir_fn.block_count > 0) {
            const b0 = &ir_fn.blocks[0];
            while (b0_entry_limit < b0.inst_count and b0.insts[b0_entry_limit].op == .load_local) : (b0_entry_limit += 1) {}
        }

        for (0..ir_fn.block_count) |bi| {
            const blk = &ir_fn.blocks[bi];
            for (0..blk.inst_count) |ii| {
                const inst = blk.insts[ii];
                if (isCallClobberingOp(inst.op)) has_calls = true;
                switch (inst.op) {
                    .load_local, .store_local, .addr_of, .alloca => {
                        var match_pi: ?usize = null;
                        for (0..@min(ir_fn.param_count, 6)) |pi| {
                            if (inst.slot == ir_fn.param_slots[pi]) {
                                match_pi = pi;
                                break;
                            }
                        }
                        if (match_pi) |pi| {
                            if (inst.op == .load_local and bi == 0 and ii < b0_entry_limit) {
                                entry_load_cnt[pi] += 1;
                                self.param_target_vreg[pi] = inst.dest;
                            } else if (inst.op == .load_local) {
                                non_entry_load_cnt[pi] += 1;
                            } else {
                                slot_written_or_addr[pi] = true;
                            }
                        } else {
                            other_slot_used = true;
                        }
                    },
                    else => {},
                }
            }
        }

        if (ir_fn.param_count <= 6) {
            for (0..@min(ir_fn.param_count, 6)) |pi| {
                const ps = ir_fn.param_slots[pi];
                const tv = self.param_target_vreg[pi];
                if (ps < ir_fn.local_addr_taken.len and !ir_fn.local_addr_taken[ps] and
                    !slot_written_or_addr[pi] and non_entry_load_cnt[pi] == 0 and
                    entry_load_cnt[pi] == 1 and tv > 0 and tv < MAX_VREGS)
                {
                    self.param_reg_only[pi] = true;
                    self.param_load_skip[pi] = true;
                } else {
                    other_slot_used = true;
                }
            }
        } else {
            other_slot_used = true;
        }

        // Keep frame pointer when spills exist, non-param stack slots exist, or >6 params
        self.cur_frame_active = other_slot_used or (self.cur_num_spills > 0) or (ir_fn.param_count > 6);
        return has_calls;
    }

    fn emitParallelRegParamMoves(self: *IRCodegen, ir_fn: *const IRFn) void {
        const Item = struct { dst_vreg: u16, dst_phys: u8, src_phys: u8, active: bool };
        var items: [6]Item = undefined;
        var count: usize = 0;

        for (0..@min(ir_fn.param_count, 6)) |pi| {
            if (!self.param_reg_only[pi]) continue;
            const tv = self.param_target_vreg[pi];
            if (self.vregPhys(tv)) |dp| {
                if (dp != ARG_REGS[pi]) {
                    items[count] = .{ .dst_vreg = tv, .dst_phys = dp, .src_phys = ARG_REGS[pi], .active = true };
                    count += 1;
                }
            } else {
                // Target vreg spilled -> store directly into spill slot
                self.storeRegToVreg(ARG_REGS[pi], tv);
            }
        }

        var rem = true;
        while (rem) {
            rem = false;
            var prog = false;
            for (0..count) |i| {
                if (!items[i].active) continue;
                rem = true;
                var conflict = false;
                for (0..count) |j| {
                    if (j != i and items[j].active and items[j].src_phys == items[i].dst_phys) {
                        conflict = true;
                        break;
                    }
                }
                if (!conflict) {
                    self.movRegReg(items[i].dst_phys, items[i].src_phys);
                    items[i].active = false;
                    prog = true;
                    break;
                }
            }
            if (rem and !prog) {
                for (0..count) |i| {
                    if (!items[i].active) continue;
                    const victim = items[i].dst_phys;
                    self.movRegReg(11, victim); // r11 scratch
                    for (0..count) |j| {
                        if (items[j].active and items[j].src_phys == victim) items[j].src_phys = 11;
                    }
                    break;
                }
            }
        }
    }

    fn compileFn(self: *IRCodegen, fi: u32) void {
        const f = &self.fns[fi];
        const ir_fn = &self.ir.fns[f.ir_fn_idx];

        self.cur_fn_idx = fi;
        self.cur_total_locals = ir_fn.total_locals;
        self.deferred_div64_count = 0;
        self.allocRegsForFn(ir_fn);
        // Runs after allocRegsForFn because it reads the tables that pass fills
        // in: which constants were elided, which vregs live across a call, which
        // accesses were folded into an addressing mode.
        self.analyzeFpCache(ir_fn);
        self.analyzeFpPins(ir_fn);
        const has_calls = self.detectEntryRegOnlyParams(ir_fn);
        var has_stack_addr_taken = false;
        for (ir_fn.local_addr_taken[0..@min(ir_fn.total_locals, 256)]) |at| {
            if (at) {
                has_stack_addr_taken = true;
                break;
            }
        }
        self.cur_canary_active = self.cur_frame_active and has_stack_addr_taken;

        // Check whether function qualifies for shrink-wrapping:
        // B0 only inspects register-only params/constants, compares, and branches to an immediate-return leaf block.
        var shrink_ret_bi: u16 = 0xFFFF;
        var shrink_cont_bi: u16 = 0xFFFF;
        var can_shrink = !self.cur_frame_active and self.cur_callee_count > 0 and
            ir_fn.param_count > 0 and ir_fn.param_count <= 6 and ir_fn.block_count >= 3;
        // A parked multiplier is materialised at the top of the function body,
        // after the prologue has loaded it and (for a callee-saved register)
        // after the prologue has saved that register. Shrink-wrapping exists to
        // skip the prologue on the paths that return immediately, so the two
        // cannot coexist: rather than give up the hoisted multiplier - which is
        // what a framed or calling function with a constant division in a loop
        // actually wants - give up the shrink wrap. The prologue it would have
        // skipped is two moves and, at worst, one push.
        if (self.cur_magic_count > 0) can_shrink = false;

        // The shrink state is strictly per function and MUST be cleared here,
        // unconditionally. The three emitters that act on it (emitFusedBranchTail,
        // which both fused compare-and-branch paths share, and the .cond_jump arm
        // below) decide purely from
        // `cur_shrink_shared and cur_bi == 0`; they have no visibility into
        // `can_shrink`. Until this reset the fields were written only on the
        // can_shrink path, so every function that could not shrink inherited the
        // previous function's state. A function whose entry block happens to end
        // in a cond_jump then emitted the *previous* function's early return:
        // it jumped to the previous function's continuation block index and
        // returned the previous function's shrink_ret_imm. Downstream functions
        // were silently miscompiled or crashed, depending on what that stale
        // block index happened to land on.
        //
        // This is reachable without any optimizer help -- it only needs one
        // function that shrinks with a *shared* early-return block (so
        // shrink_ret_shared is true) followed by one that cannot shrink and
        // whose B0 ends in a cond_jump. threaded-condition folding produces
        // exactly that pair routinely, because merging the flag diamond adds a
        // second edge to the constant-return block and flips it from the
        // exclusive (shared=false) to the shared form.
        //
        // Clearing up front is safe for the shrinking case too: the can_shrink
        // path repopulates every field below once its own checks pass.
        self.cur_shrink_shared = false;
        self.cur_shrink_ret_vreg = 0;
        self.cur_shrink_ret_imm = 0;
        self.cur_shrink_ret_is_imm = false;
        self.cur_shrink_cont_bi = 0xFFFF;

        if (can_shrink) {
            for (0..ir_fn.param_count) |pi| {
                const tv = self.param_target_vreg[pi];
                if (!self.param_reg_only[pi] or tv == 0 or tv >= MAX_VREGS or self.vreg_elided_const[tv]) {
                    can_shrink = false;
                    break;
                }
            }
        }
        if (can_shrink) {
            const self_fn_name = self.irFnName(fi);
            for (0..ir_fn.block_count) |bi| {
                const blk = &ir_fn.blocks[bi];
                if (blk.inst_count >= 2) {
                    for (0..blk.inst_count - 1) |ii| {
                        const inst = blk.insts[ii];
                        const next_inst = blk.insts[ii + 1];
                        const is_self_call = (inst.callee_fn_idx == @as(i32, @intCast(f.ir_fn_idx))) or
                            eql(self.irFnNameByStr(inst.fn_name_start, inst.fn_name_len, inst.fn_source_id), self_fn_name);
                        if (inst.op == .call and next_inst.op == .ret and
                            (next_inst.src1 == inst.dest or next_inst.src1 == 0) and
                            is_self_call and inst.arg_count <= ARG_REGS.len)
                        {
                            can_shrink = false;
                            break;
                        }
                    }
                }
                if (!can_shrink) break;
            }
        }
        if (can_shrink) {
            var in_deg: [ir_mod.MAX_BLOCKS_PER_FN]u16 = @splat(0);
            for (0..ir_fn.block_count) |bi| {
                const blk = &ir_fn.blocks[bi];
                if (blk.inst_count == 0) continue;
                const term = blk.insts[blk.inst_count - 1];
                if (term.op == .jump) {
                    if (term.target_block < ir_fn.block_count) in_deg[term.target_block] += 1;
                } else if (term.op == .cond_jump) {
                    if (term.target_block < ir_fn.block_count) in_deg[term.target_block] += 1;
                    if (term.alt_block < ir_fn.block_count) in_deg[term.alt_block] += 1;
                }
            }
            const b0 = &ir_fn.blocks[0];
            if (in_deg[0] != 0 or b0.inst_count < 2) {
                can_shrink = false;
            } else {
                const term = b0.insts[b0.inst_count - 1];
                if (term.op != .cond_jump or term.target_block == term.alt_block or
                    term.target_block == 0 or term.alt_block == 0 or
                    term.target_block >= ir_fn.block_count or term.alt_block >= ir_fn.block_count)
                {
                    can_shrink = false;
                } else {
                    // Verify B0 only reads params/elided constants and feeds cond_jump with a fused cmp
                    var cmp_v: u16 = 0;
                    if (b0.inst_count >= 2 and isCmpOp(b0.insts[b0.inst_count - 2].op)) {
                        const ci = b0.insts[b0.inst_count - 2];
                        if (ci.dest != 0 and ci.dest == term.src1 and ci.dest < MAX_VREGS and
                            self.vreg_def_cnt[ci.dest] == 1 and self.vreg_last_use[ci.dest] == b0.inst_count - 1)
                        {
                            cmp_v = ci.dest;
                        }
                    }
                    for (0..b0.inst_count - 1) |ii| {
                        const inst = b0.insts[ii];
                        if (inst.op == .load_local) {
                            var is_pskip = false;
                            for (0..@min(ir_fn.param_count, 6)) |pi| {
                                if (self.param_load_skip[pi] and inst.dest == self.param_target_vreg[pi] and inst.slot == ir_fn.param_slots[pi]) {
                                    is_pskip = true;
                                    break;
                                }
                            }
                            if (!is_pskip) {
                                can_shrink = false;
                                break;
                            }
                        } else if (inst.op == .const_int) {
                            if (inst.dest == 0 or inst.dest >= MAX_VREGS or !self.vreg_elided_const[inst.dest]) {
                                can_shrink = false;
                                break;
                            }
                        } else if (isCmpOp(inst.op) and inst.dest != 0 and inst.dest == cmp_v) {
                            // fused compare leaves no register writes
                        } else {
                            can_shrink = false;
                            break;
                        }
                    }
                    if (can_shrink) {
                        const cands = [2]u16{ term.target_block, term.alt_block };
                        var shrink_ret_shared = false;
                        var shrink_ret_vreg: u16 = 0;
                        var shrink_ret_imm: i64 = 0;
                        var shrink_ret_is_imm = false;
                        for (cands, 0..) |cand, ci_idx| {
                            const rb = &ir_fn.blocks[cand];
                            if (rb.inst_count == 0) continue;
                            var rb_ok = true;
                            var cand_ret_vreg: u16 = 0;
                            var cand_ret_imm: i64 = 0;
                            var cand_ret_is_imm = false;
                            for (0..rb.inst_count) |ri| {
                                const rinst = rb.insts[ri];
                                if (ri + 1 < rb.inst_count) {
                                    if (rinst.op == .const_int and
                                        rinst.dest > 0 and rinst.dest < MAX_VREGS and self.vreg_elided_const[rinst.dest])
                                    {
                                        continue;
                                    }
                                    rb_ok = false;
                                    break;
                                } else {
                                    if (rinst.op != .ret) {
                                        rb_ok = false;
                                        break;
                                    }
                                    if (rinst.src1 != 0) {
                                        if (rinst.src1 < MAX_VREGS and self.vreg_elided_const[rinst.src1]) {
                                            cand_ret_is_imm = true;
                                            cand_ret_imm = self.vreg_const_imm[rinst.src1];
                                        } else {
                                            var is_param_v = false;
                                            for (0..ir_fn.param_count) |pi| {
                                                if (rinst.src1 == self.param_target_vreg[pi]) {
                                                    is_param_v = true;
                                                    cand_ret_vreg = rinst.src1;
                                                    break;
                                                }
                                            }
                                            if (!is_param_v) rb_ok = false;
                                        }
                                    }
                                }
                            }
                            if (rb_ok) {
                                if (in_deg[cand] == 1) {
                                    shrink_ret_bi = cand;
                                    shrink_cont_bi = cands[1 - ci_idx];
                                    break;
                                } else if (in_deg[cand] > 1) {
                                    shrink_ret_bi = cand;
                                    shrink_cont_bi = cands[1 - ci_idx];
                                    shrink_ret_shared = true;
                                    shrink_ret_vreg = cand_ret_vreg;
                                    shrink_ret_imm = cand_ret_imm;
                                    shrink_ret_is_imm = cand_ret_is_imm;
                                    break;
                                }
                            }
                        }
                        if (shrink_ret_bi == 0xFFFF) can_shrink = false;
                        self.cur_shrink_shared = can_shrink and shrink_ret_shared;
                        self.cur_shrink_ret_vreg = shrink_ret_vreg;
                        self.cur_shrink_ret_imm = shrink_ret_imm;
                        self.cur_shrink_ret_is_imm = shrink_ret_is_imm;
                        self.cur_shrink_cont_bi = shrink_cont_bi;
                    }
                }
            }
        }

        f.code_offset = self.code_len;

        var saved_param_regs: [6]u8 = @splat(NO_REG);
        const saved_callee_count: u32 = self.cur_callee_count;
        const saved_stack_adj: u32 = if (has_calls and (saved_callee_count % 2 == 0)) 8 else 0;
        var b0_reloc_start: u32 = self.reloc_count;

        if (can_shrink) {
            for (0..ir_fn.param_count) |pi| {
                const tv = self.param_target_vreg[pi];
                saved_param_regs[pi] = self.vreg_reg[tv];
                self.vreg_reg[tv] = ARG_REGS[pi];
            }
            self.cur_callee_count = 0;
            self.cur_stack_adj = 0;
            b0_reloc_start = self.reloc_count;
            f.param_store_offset = self.code_len;
        } else if (self.cur_frame_active) {
            self.emit8(0x55); // push rbp
            self.movRegReg(5, 4); // mov rbp, rsp
            const total_slots = ir_fn.total_locals + self.cur_num_spills + self.cur_callee_count + @as(u32, if (self.cur_canary_active) 1 else 0);
            const aligned_frame = ((total_slots * 8) + 15) & ~@as(u32, 15);
            if (aligned_frame > 0) self.subRspImm(aligned_frame);

            if (self.cur_canary_active) {
                self.mov64imm(11, DATA_VADDR + 0x78);
                self.emit8(0x4D);
                self.emit8(0x8B);
                self.emit8(0x1B); // mov r11, [r11]
                self.emit8(0x4C);
                self.emit8(0x89);
                self.emit8(0x5D);
                self.emit8(0xF8); // mov [rbp - 8], r11
                self.emit8(0x45);
                self.emit8(0x31);
                self.emit8(0xDB); // xor r11d, r11d
            }

            const data_slots = ir_fn.total_locals + self.cur_num_spills;
            for (0..self.cur_callee_count) |k| {
                self.storeRegToSlot(self.cur_callee_regs[k], data_slots + 1 + @as(u32, @intCast(k)));
            }
            self.cur_stack_adj = 0;
        } else {
            for (0..self.cur_callee_count) |k| {
                self.pushReg(self.cur_callee_regs[k]);
            }
            // Entry rsp is 16k + 8. Align rsp to 16 bytes before making nested calls.
            self.cur_stack_adj = if (has_calls and (self.cur_callee_count % 2 == 0)) 8 else 0;
            self.subRspImm(self.cur_stack_adj);
        }

        if (!can_shrink) {
            // Tail calls jump here with updated args in ABI regs
            f.param_store_offset = self.code_len;
            for (0..@min(ir_fn.param_count, ARG_REGS.len)) |pi| {
                if (!self.param_reg_only[pi]) {
                    self.storeRegToSlot(ARG_REGS[pi], ir_fn.param_slots[pi]);
                }
            }
            // Handle 7th and 8th stack parameters ([rbp + 16], [rbp + 24])
            if (ir_fn.param_count > 6 and self.cur_frame_active) {
                for (6..@min(ir_fn.param_count, 8)) |pi| {
                    const caller_off: i32 = 16 + @as(i32, @intCast(pi - 6)) * 8;
                    self.emitMemLoadDisp(0, 5, caller_off);
                    self.storeRegToSlot(0, ir_fn.param_slots[pi]);
                }
            }
            self.emitParallelRegParamMoves(ir_fn);
        }

        var emit_order: [ir_mod.MAX_BLOCKS_PER_FN]u16 = undefined;
        if (can_shrink) {
            if (!self.cur_shrink_shared) {
                emit_order[0] = 0;
                emit_order[1] = shrink_ret_bi;
                emit_order[2] = shrink_cont_bi;
                var oi: usize = 3;
                for (1..ir_fn.block_count) |bi_u| {
                    const bu: u16 = @intCast(bi_u);
                    if (bu == shrink_ret_bi or bu == shrink_cont_bi) continue;
                    emit_order[oi] = bu;
                    oi += 1;
                }
            } else {
                emit_order[0] = 0;
                emit_order[1] = shrink_cont_bi;
                var oi: usize = 2;
                for (1..ir_fn.block_count) |bi_u| {
                    const bu: u16 = @intCast(bi_u);
                    if (bu == shrink_cont_bi) continue;
                    emit_order[oi] = bu;
                    oi += 1;
                }
            }
        } else {
            for (0..ir_fn.block_count) |bi_u| {
                emit_order[bi_u] = @intCast(bi_u);
            }
        }

        var block_base_pos: [ir_mod.MAX_BLOCKS_PER_FN]u32 = @splat(0);
        {
            var p: u32 = 0;
            for (0..ir_fn.block_count) |bi| {
                block_base_pos[bi] = p;
                p += ir_fn.blocks[bi].inst_count;
            }
        }

        // NOTE: this function used to pre-load the constant-divisor magic
        // multipliers into rcx/r11 once (per function, or per loop header) and
        // remember them in cur_rcx_const / cur_r11_const. That is unsound: rcx is
        // the implicit divisor register for `div`, so any runtime `/` or `%` in
        // the function overwrote the parked magic and every later constant
        // division multiplied by the runtime divisor instead, silently giving
        // wrong answers at -O2 (the VM and -O0/-O1 were correct). Hoisting is
        // gone; each constant division loads its magic inline. Measured cost:
        // none (geomean 0.99x over the speed_compare suite).

        var is_loop_header: [ir_mod.MAX_BLOCKS_PER_FN]bool = @splat(false);
        for (0..ir_fn.block_count) |bi| {
            const blk = &ir_fn.blocks[bi];
            if (blk.inst_count == 0) continue;
            const term = blk.insts[blk.inst_count - 1];
            if (term.op == .jump) {
                if (term.target_block <= bi and term.target_block < ir_fn.block_count) is_loop_header[term.target_block] = true;
            } else if (term.op == .cond_jump) {
                if (term.target_block <= bi and term.target_block < ir_fn.block_count) is_loop_header[term.target_block] = true;
                if (term.alt_block <= bi and term.alt_block < ir_fn.block_count) is_loop_header[term.alt_block] = true;
            }
        }

        if (!can_shrink) {
            // Materialise each reused wide constant once, after callee-saved
            // registers have been saved by the prologue.
            for (self.cur_keep_const_vregs[0..self.cur_keep_const_count]) |kv| {
                const preg = self.vregPhys(kv) orelse continue;
                self.mov64imm(preg, @bitCast(self.vreg_const_imm[kv]));
            }
            for (self.cur_magic_vals[0..self.cur_magic_count], 0..) |mv, k| {
                self.mov64imm(self.cur_extra_callee[k], @bitCast(mv));
            }
        }

        const fn_name = self.irFnName(fi);

        for (0..ir_fn.block_count) |ord_i| {
            if (can_shrink and ((!self.cur_shrink_shared and ord_i == 2) or (self.cur_shrink_shared and ord_i == 1))) {
                const prologue_pos = self.code_len;
                for (b0_reloc_start..self.reloc_count) |ri| {
                    if (self.relocs[ri].target_kind == .block and self.relocs[ri].target_id == shrink_cont_bi) {
                        self.relocs[ri].target_kind = .code_offset;
                        self.relocs[ri].target_id = prologue_pos;
                    }
                }
                self.cur_callee_count = saved_callee_count;
                self.cur_stack_adj = saved_stack_adj;
                for (0..ir_fn.param_count) |pi| {
                    self.vreg_reg[self.param_target_vreg[pi]] = saved_param_regs[pi];
                }
                for (0..self.cur_callee_count) |k| {
                    self.pushReg(self.cur_callee_regs[k]);
                }
                self.subRspImm(self.cur_stack_adj);
                f.param_store_offset = self.code_len;
                self.emitParallelRegParamMoves(ir_fn);
                for (self.cur_keep_const_vregs[0..self.cur_keep_const_count]) |kv| {
                    const preg = self.vregPhys(kv) orelse continue;
                    self.mov64imm(preg, @bitCast(self.vreg_const_imm[kv]));
                }
                for (self.cur_magic_vals[0..self.cur_magic_count], 0..) |mv, k| {
                    self.mov64imm(self.cur_extra_callee[k], @bitCast(mv));
                }
            }
            const bi = emit_order[ord_i];
            self.cur_rcx_const = null;
            self.cur_r11_const = null;
            if (is_loop_header[bi]) {
                const rem = self.code_len % ALIGN_LOOP_MOD;
                if (rem != 0) {
                    self.emitNopPadding(ALIGN_LOOP_MOD - rem);
                }
            }
            self.cur_next_emit_bi = if (ord_i + 1 < ir_fn.block_count and !(can_shrink and !self.cur_shrink_shared and ord_i == 1))
                emit_order[ord_i + 1]
            else
                0xFFFF;
            self.block_offsets[fi][bi] = self.code_len;
            // The cache models what is in the SSE registers at one point in the
            // instruction stream, and the stream is only guaranteed to run in
            // emission order *within* a block. Across blocks the CFG can reach a
            // block by a path that skipped whatever loaded a value, so every
            // block starts from an empty cache: a value that outlives its block
            // is escaped by the analysis and is reloaded from its GPR home,
            // which the write-through keeps current. Costs nothing here - the
            // chains and the repeated literal factors that pay off are all
            // inside one block - and it is what makes a constant loaded in a
            // conditional block unreadable as though it were loaded everywhere.
            // The block being entered and the block emitted immediately before
            // it are passed so a vreg whose last use is a store in this block
            // keeps its SSE mapping when the definition block is the immediately
            // preceding block in emission order (a fall-through): no call sits
            // in between, so the register physically still holds the value. Any
            // other predecessor path drops the mapping at its own boundary, so
            // preserving here would resurrect a stale register.
            const prev_emit_bi: u16 = if (ord_i > 0) emit_order[ord_i - 1] else 0xFFFF;
            // An unreachable block (a lone `unreachable_trap`) never executes,
            // so its trap instruction does not physically clobber the SSE file.
            // Skipping the drop here lets a fp_store_last_use mapping survive
            // across the dead block to its store in the next live block, which
            // is what the preservation logic above already assumes.
            const blk_entry = &ir_fn.blocks[bi];
            const entry_unreachable = blk_entry.inst_count == 0 or
                (blk_entry.inst_count == 1 and blk_entry.insts[0].op == .unreachable_trap);
            if (!entry_unreachable) {
                self.fpCacheDropAll(prev_emit_bi, bi, false);
            }
            // A block of the pinned loop is the one place the cache does not
            // start empty: its literal factors were loaded in the tail of
            // whichever block jumped in, or came round the back edge.
            self.fp_pin_active = (self.fp_pin_lo != 0xFFFF and bi >= self.fp_pin_lo and bi <= self.fp_pin_hi);
            if (self.fp_pin_active) self.fpPinsMarkResident();
            const blk = &ir_fn.blocks[bi];
            var ii: u16 = 0;
            while (ii < blk.inst_count) {
                const cur_pos = block_base_pos[bi] + ii;
                const inst = blk.insts[ii];

                // Fold `product >> 32`, `product ^ shifted`, `index + imm`,
                // and the final XOR into an in-place sequence. The first XOR,
                // shift, and index temporary were removed from the allocator by
                // the matching analysis; the final result shares product's GPR.
                if ((inst.op == .shr or inst.op == .ushr) and inst.dest > 0 and inst.dest < MAX_VREGS and
                    self.vreg_fused_xor_start[inst.dest])
                {
                    const fusion = self.matchFusedXor32(blk, @intCast(ii)) orelse {
                        self.invalid_reference = true;
                        return;
                    };
                    self.cur_inst_pos = cur_pos;
                    self.emitFusedXor32(fusion);
                    ii += fusion.skip_count;
                    continue;
                }

                // planAddrFolds folded this value into a later memory operand:
                // the addressing mode computes it, so there is nothing to emit
                // and the allocator was told to skip it.
                if (inst.dest > 0 and inst.dest < MAX_VREGS and self.vreg_fold_away[inst.dest]) {
                    switch (inst.op) {
                        .add, .call_ptr_add, .shl, .mul => {
                            ii += 1;
                            continue;
                        },
                        else => {},
                    }
                }

                // Skip entry load_local already materialized directly by emitParallelRegParamMoves
                if (bi == 0 and inst.op == .load_local) {
                    var skipped = false;
                    for (0..@min(ir_fn.param_count, 6)) |pi| {
                        if (self.param_load_skip[pi] and inst.dest == self.param_target_vreg[pi] and inst.slot == ir_fn.param_slots[pi]) {
                            skipped = true;
                            break;
                        }
                    }
                    if (skipped) {
                        ii += 1;
                        continue;
                    }
                }

                // Fused bit_and + cmp zero + cond_jump -> test reg, imm; jcc
                if (ii + 2 < blk.inst_count) {
                    const next_inst = blk.insts[ii + 1];
                    const next2_inst = blk.insts[ii + 2];
                    if (inst.op == .bit_and and (next_inst.op == .cmp_eq or next_inst.op == .cmp_ne) and
                        next2_inst.op == .cond_jump and
                        inst.dest != 0 and next_inst.src1 == inst.dest and
                        inst.dest < MAX_VREGS and self.vreg_def_cnt[inst.dest] == 1 and
                        self.vreg_last_use[inst.dest] == cur_pos + 1 and
                        next_inst.dest != 0 and next2_inst.src1 == next_inst.dest and
                        next_inst.dest < MAX_VREGS and self.vreg_def_cnt[next_inst.dest] == 1 and
                        self.vreg_last_use[next_inst.dest] == cur_pos + 2)
                    {
                        const is_c2 = next_inst.src2 > 0 and next_inst.src2 < MAX_VREGS and self.vreg_const_known[next_inst.src2];
                        if (is_c2 and self.vreg_const_imm[next_inst.src2] == 0) {
                            const is_mask_c = inst.src2 > 0 and inst.src2 < MAX_VREGS and self.vreg_const_known[inst.src2];
                            if (is_mask_c and fitsI32NonMin(self.vreg_const_imm[inst.src2])) {
                                const mask: i32 = @intCast(self.vreg_const_imm[inst.src2]);
                                const src_reg = self.vregPhys(inst.src1) orelse blk_s: {
                                    self.loadVregToReg(inst.src1, 0);
                                    break :blk_s 0;
                                };
                                self.emitRex(0, src_reg);
                                self.emit8(0xF7);
                                self.emitModRM(3, 0, src_reg);
                                self.emit32(@bitCast(mask));
                                const cc: u8 = if (next_inst.op == .cmp_eq) 0x4 else 0x5;
                                if (next2_inst.target_block == self.cur_next_emit_bi) {
                                    _ = self.emitJccReloc(cc ^ 1, .block, next2_inst.alt_block, fi);
                                } else if (next2_inst.alt_block == self.cur_next_emit_bi) {
                                    _ = self.emitJccReloc(cc, .block, next2_inst.target_block, fi);
                                } else {
                                    _ = self.emitJccReloc(cc, .block, next2_inst.target_block, fi);
                                    _ = self.emitJmpReloc(.block, next2_inst.alt_block, fi);
                                }
                                ii += 3;
                                continue;
                            }
                        }
                    }

                    // Fused bit_and + cmp zero + select -> test reg, imm; cmovcc
                    if (inst.op == .bit_and and (next_inst.op == .cmp_eq or next_inst.op == .cmp_ne) and
                        next2_inst.op == .select and
                        inst.dest != 0 and next_inst.src1 == inst.dest and
                        inst.dest < MAX_VREGS and self.vreg_def_cnt[inst.dest] == 1 and
                        self.vreg_last_use[inst.dest] == cur_pos + 1 and
                        next_inst.dest != 0 and next2_inst.src1 == next_inst.dest and
                        next_inst.dest < MAX_VREGS and self.vreg_def_cnt[next_inst.dest] == 1 and
                        self.vreg_last_use[next_inst.dest] == cur_pos + 2)
                    {
                        const is_c2 = next_inst.src2 > 0 and next_inst.src2 < MAX_VREGS and self.vreg_const_known[next_inst.src2];
                        if (is_c2 and self.vreg_const_imm[next_inst.src2] == 0) {
                            const is_mask_c = inst.src2 > 0 and inst.src2 < MAX_VREGS and self.vreg_const_known[inst.src2];
                            if (is_mask_c and fitsI32NonMin(self.vreg_const_imm[inst.src2])) {
                                const mask: i32 = @intCast(self.vreg_const_imm[inst.src2]);
                                const src_reg = self.vregPhys(inst.src1) orelse blk_s: {
                                    self.loadVregToReg(inst.src1, 0);
                                    break :blk_s 0;
                                };

                                self.emitRex(0, src_reg);
                                self.emit8(0xF7);
                                self.emitModRM(3, 0, src_reg);
                                self.emit32(@bitCast(mask));

                                const dst = self.vregPhys(next2_inst.dest) orelse 0;
                                const true_v = next2_inst.src2;
                                const false_v = if (next2_inst.arg_count > 0) next2_inst.args[0] else 0;

                                if (self.vregPhys(false_v) != dst) {
                                    self.loadVregToRegNoFlags(false_v, dst);
                                }
                                const true_phys = self.vregPhys(true_v);
                                const scratch: u8 = if (true_phys != null and true_phys.? != dst)
                                    true_phys.?
                                else blk_sc: {
                                    const sc: u8 = if (dst != 1) 1 else 2;
                                    self.loadVregToRegNoFlags(true_v, sc);
                                    break :blk_sc sc;
                                };

                                const cc: u8 = if (next_inst.op == .cmp_eq) 0x4 else 0x5;
                                self.emitRex(dst, scratch);
                                self.emit8(0x0F);
                                self.emit8(0x40 | cc); // cmov<cc> dst, scratch
                                self.emitModRM(3, dst, scratch);

                                if (self.vregPhys(next2_inst.dest) == null) {
                                    self.storeRegToVreg(dst, next2_inst.dest);
                                }
                                ii += 3;
                                continue;
                            }
                        }
                    }
                }

                // Fused |x|: t = neg x; c = cmp_gt x, t; r = select c ? x : t
                // -> mov rt, rx; neg rt; cmovg rt, rx. `neg` leaves the sign of
                // -x in SF, so `cmovg` fires exactly when -x > 0, that is when
                // x < 0; for x == 0 the zero flag holds it off and for
                // x == i64::MIN overflow sets SF == OF, which is what the
                // compare it replaces also concluded. Same four corners, three
                // instructions instead of five.
                if (inst.op == .neg and ii + 2 < blk.inst_count and
                    inst.src1 > 0 and inst.src1 < MAX_VREGS and inst.dest < MAX_VREGS)
                {
                    const ac = blk.insts[ii + 1];
                    const as = blk.insts[ii + 2];
                    if (as.dest > 0 and as.dest < MAX_VREGS and
                        self.vreg_abs_alias[as.dest] == inst.src1 and
                        ac.op == .cmp_gt and ac.src1 == inst.src1 and ac.src2 == inst.dest and
                        as.op == .select and as.src1 == ac.dest and as.src2 == inst.src1 and
                        as.arg_count > 0 and as.args[0] == inst.dest)
                    {
                        const xr = self.vregPhys(inst.src1);
                        const rr = self.vregPhys(as.dest);
                        var taken: u16 = 0;
                        if (xr) |r| taken |= @as(u16, 1) << @intCast(r);
                        if (rr) |r| taken |= @as(u16, 1) << @intCast(r);
                        if (xr != null and rr != null and xr.? == rr.?) {
                            const rd = rr.?;
                            const rt = self.pickScratchReg(taken);
                            self.movRegReg(rt, rd);
                            self.emitNegReg(rt);
                            self.emitCmovRegReg(rd, rt, 0xF); // cmovg
                        } else {
                            const rd: u8 = rr orelse 0;
                            taken |= @as(u16, 1) << @intCast(rd);
                            self.loadVregToReg(inst.src1, rd);
                            const rt = self.pickScratchReg(taken);
                            self.movRegReg(rt, rd);
                            self.emitNegReg(rt);
                            self.emitCmovRegReg(rd, rt, 0xF); // cmovg
                            if (rr == null) self.storeRegToVreg(rd, as.dest);
                        }
                        ii += 3;
                        continue;
                    }
                }

                // Fused mul(3,5,9) + add imm -> lea dst, [src + src*scale + disp]
                if (ii + 1 < blk.inst_count) {
                    const next_inst = blk.insts[ii + 1];
                    if (inst.op == .mul and next_inst.op == .add and
                        inst.dest != 0 and (next_inst.src1 == inst.dest or next_inst.src2 == inst.dest) and
                        inst.dest < MAX_VREGS and
                        (next_inst.dest == inst.dest or (self.vreg_def_cnt[inst.dest] == 1 and self.vreg_last_use[inst.dest] == cur_pos + 1)))
                    {
                        const is_mul_c = inst.src2 > 0 and inst.src2 < MAX_VREGS and self.vreg_const_known[inst.src2];
                        const other_add_v = if (next_inst.src1 == inst.dest) next_inst.src2 else next_inst.src1;
                        const is_add_c = other_add_v > 0 and other_add_v < MAX_VREGS and self.vreg_const_known[other_add_v];
                        if (is_mul_c and is_add_c) {
                            const mul_val = self.vreg_const_imm[inst.src2];
                            const add_val = self.vreg_const_imm[other_add_v];
                            const scale_opt: ?u2 = switch (mul_val) {
                                3 => 1,
                                5 => 2,
                                9 => 3,
                                else => null,
                            };
                            if (scale_opt) |scale| {
                                if (fitsI32NonMin(add_val)) {
                                    const disp: i32 = @intCast(add_val);
                                    const src_reg = self.vregPhys(inst.src1) orelse blk_s: {
                                        self.loadVregToReg(inst.src1, 0);
                                        break :blk_s 0;
                                    };
                                    const dst_reg = self.vregPhys(next_inst.dest) orelse 0;
                                    self.emitLeaRegIdxScaleDisp(dst_reg, src_reg, src_reg, scale, disp);
                                    if (self.vregPhys(next_inst.dest) == null) {
                                        self.storeRegToVreg(dst_reg, next_inst.dest);
                                    }
                                    ii += 2;
                                    continue;
                                }
                            }
                        }
                    }
                }

                // Fused compare + cond_jump optimization
                if (ii + 1 < blk.inst_count) {
                    const next_inst = blk.insts[ii + 1];
                    if (isCmpOp(inst.op) and next_inst.op == .cond_jump and
                        inst.dest != 0 and next_inst.src1 == inst.dest and
                        inst.dest < MAX_VREGS and self.vreg_def_cnt[inst.dest] == 1 and
                        self.vreg_last_use[inst.dest] == cur_pos + 1)
                    {
                        self.compileFusedCmpBranch(inst, next_inst, @intCast(bi), fi);
                        ii += 2;
                        continue;
                    }

                    // Same fusion for the floating-point comparisons whose truth
                    // is one condition code, which is where the inner loops of
                    // the training kernels spend their compare.
                    if (isFpBranchFusable(inst.op) and next_inst.op == .cond_jump and
                        inst.dest != 0 and next_inst.src1 == inst.dest and
                        inst.dest < MAX_VREGS and self.vreg_def_cnt[inst.dest] == 1 and
                        self.vreg_last_use[inst.dest] == cur_pos + 1)
                    {
                        // fpEmitCompare releases an operand at its last use and
                        // reads the position from cur_inst_pos, which the loop
                        // only assigns further down, just before compileIRInst.
                        self.cur_inst_pos = cur_pos;
                        self.compileFusedFcmpBranch(inst, next_inst, @intCast(bi), fi);
                        ii += 2;
                        continue;
                    }

                    // Fused compare + select optimization -> cmp / test; cmovcc
                    //
                    // One compare can feed a whole *run* of selects: that is
                    // what a diamond assigning several variables turns into
                    // (see diamondCopiesToSelect in kor/opt.zig). Every cmov in
                    // the run reads the same flags, so the compare is emitted
                    // once and each select costs a cmov plus the moves that put
                    // its two arms in place - never a second test, and never a
                    // branch to mispredict.
                    if (isCmpOp(inst.op) and next_inst.op == .select and
                        inst.dest != 0 and next_inst.src1 == inst.dest and
                        inst.dest < MAX_VREGS and self.vreg_def_cnt[inst.dest] == 1)
                    {
                        var n_sel: u16 = 0;
                        while (ii + 1 + n_sel < blk.inst_count) : (n_sel += 1) {
                            const sel = blk.insts[ii + 1 + n_sel];
                            if (sel.op != .select or sel.src1 != inst.dest or sel.dest == 0) break;
                        }
                        // The compare's last reader has to be the run's final
                        // select, or something else still needs the 0/1 value
                        // and it would have to be materialised after all.
                        if (n_sel > 0 and self.vreg_last_use[inst.dest] == cur_pos + n_sel) {
                            const eff_op = self.emitCmpOperands(inst.op, inst.src1, inst.src2);
                            const cc = cmpCc(eff_op);
                            for (0..n_sel) |k| {
                                const sel = blk.insts[ii + 1 + k];
                                const dst = self.vregPhys(sel.dest) orelse 0;
                                const true_v = sel.src2;
                                const false_v = if (sel.arg_count > 0) sel.args[0] else 0;

                                if (self.vregPhys(false_v) != dst) {
                                    self.loadVregToRegNoFlags(false_v, dst);
                                }
                                const true_phys = self.vregPhys(true_v);
                                const scratch: u8 = if (true_phys != null and true_phys.? != dst)
                                    true_phys.?
                                else blk_sc: {
                                    const sc: u8 = if (dst != 1) 1 else 2;
                                    self.loadVregToRegNoFlags(true_v, sc);
                                    break :blk_sc sc;
                                };

                                self.emitRex(dst, scratch);
                                self.emit8(0x0F);
                                self.emit8(0x40 | cc); // cmov<cc> dst, scratch
                                self.emitModRM(3, dst, scratch);

                                if (self.vregPhys(sel.dest) == null) {
                                    self.storeRegToVreg(dst, sel.dest);
                                }
                            }
                            ii += 1 + n_sel;
                            continue;
                        }
                    }

                    // Fused ptr arithmetic (add / call_ptr_add) + inline memory access (read/write byte/u32/u64)
                    if ((inst.op == .add or inst.op == .call_ptr_add) and inst.dest != 0 and
                        inst.dest < MAX_VREGS and self.vreg_def_cnt[inst.dest] == 1 and
                        self.vreg_last_use[inst.dest] == cur_pos + 1)
                    {
                        const mem_sz: u8 = switch (next_inst.op) {
                            .call_read_byte, .call_write_byte => 1,
                            .call_read_u32, .call_write_u32 => 4,
                            .call_read_u64, .call_write_u64 => 8,
                            else => 0,
                        };
                        const is_mem_write = switch (next_inst.op) {
                            .call_write_byte, .call_write_u32, .call_write_u64 => true,
                            else => false,
                        };
                        if (mem_sz != 0 and next_inst.arg_count >= 1 and next_inst.args[0] == inst.dest and
                            (!is_mem_write or (next_inst.arg_count >= 2 and next_inst.args[1] != inst.dest)))
                        {
                            const p1 = if (inst.op == .add) inst.src1 else inst.args[0];
                            const p2 = if (inst.op == .add) inst.src2 else inst.args[1];
                            const r1 = self.vregPhys(p1);
                            const r2 = self.vregPhys(p2);
                            var computed_r11 = false;
                            if (r1 != null and r2 != null) {
                                self.emitLeaRegIdxScale(11, r1.?, r2.?, 0);
                                computed_r11 = true;
                            } else if (r1 != null and p2 > 0 and p2 < MAX_VREGS and self.vreg_const_known[p2] and fitsI32NonMin(self.vreg_const_imm[p2])) {
                                self.emitLeaRegDisp(11, r1.?, @intCast(self.vreg_const_imm[p2]));
                                computed_r11 = true;
                            } else if (r2 != null and p1 > 0 and p1 < MAX_VREGS and self.vreg_const_known[p1] and fitsI32NonMin(self.vreg_const_imm[p1])) {
                                self.emitLeaRegDisp(11, r2.?, @intCast(self.vreg_const_imm[p1]));
                                computed_r11 = true;
                            }
                            if (computed_r11) {
                                // A hoisted span guard (see kor/opt.zig
                                // BOUNDS-HOIST) already proved this access lies
                                // inside [start, start+len) of one live chunk,
                                // so the fused form skips its own probe exactly
                                // like the unfused one below.
                                if (!next_inst.unchecked_access) self.emitPtrTrapN(11, mem_sz);
                                if (!is_mem_write) {
                                    const dst_reg: u8 = self.vregPhys(next_inst.dest) orelse 0;
                                    switch (mem_sz) {
                                        1 => self.emitMemLoadByte(dst_reg, 11),
                                        4 => self.emitMemLoadU32(dst_reg, 11),
                                        8 => self.emitMemLoadDisp(dst_reg, 11, 0),
                                        else => unreachable,
                                    }
                                    if (next_inst.dest != 0 and self.vregPhys(next_inst.dest) == null) {
                                        self.storeRegToVreg(dst_reg, next_inst.dest);
                                    }
                                } else {
                                    const val_v = next_inst.args[1];
                                    if (mem_sz == 1 and val_v > 0 and val_v < MAX_VREGS and self.vreg_const_known[val_v]) {
                                        const imm8: u8 = @truncate(@as(u64, @bitCast(self.vreg_const_imm[val_v])));
                                        self.emitMemStoreByteImm(11, imm8);
                                    } else {
                                        const val_reg: u8 = self.vregPhys(val_v) orelse blk_val: {
                                            self.loadVregToReg(val_v, 1);
                                            break :blk_val 1;
                                        };
                                        switch (mem_sz) {
                                            1 => self.emitMemStoreByte(11, val_reg),
                                            4 => self.emitMemStoreU32(11, val_reg),
                                            8 => self.emitMemStoreDisp(11, val_reg, 0),
                                            else => unreachable,
                                        }
                                    }
                                    if (next_inst.dest != 0) {
                                        if (self.vregPhys(next_inst.dest)) |dr| {
                                            self.xorReg(dr, dr);
                                        } else {
                                            self.xorReg(0, 0);
                                            self.storeRegToVreg(0, next_inst.dest);
                                        }
                                    }
                                }
                                ii += 2;
                                continue;
                            }
                        }
                    }

                    // Fused (x +/- imm) + 1-arg call -> lea rdi, [x +/- imm]; call
                    if ((inst.op == .add or inst.op == .sub) and next_inst.op == .call and
                        next_inst.arg_count == 1 and inst.dest != 0 and next_inst.args[0] == inst.dest and
                        inst.dest < MAX_VREGS and self.vreg_def_cnt[inst.dest] == 1 and
                        self.vreg_last_use[inst.dest] == cur_pos + 1 and
                        self.vregPhys(inst.src1) != null and
                        inst.src2 > 0 and inst.src2 < MAX_VREGS and self.vreg_const_known[inst.src2])
                    {
                        const imm = self.vreg_const_imm[inst.src2];
                        if (imm > std.math.minInt(i32) and imm <= std.math.maxInt(i32)) {
                            const callee_fi = self.resolveCallTarget(next_inst) orelse {
                                self.invalid_reference = true;
                                return;
                            };
                            const disp: i32 = if (inst.op == .add) @intCast(imm) else -@as(i32, @intCast(imm));
                            self.emitLeaRegDisp(ARG_REGS[0], self.vregPhys(inst.src1).?, disp);
                            self.emitCallReloc(.fn_call, callee_fi);

                            // Check if call result is immediately used in binop + ret
                            if (ii + 3 < blk.inst_count) {
                                const next2 = blk.insts[ii + 2];
                                const next3 = blk.insts[ii + 3];
                                if ((next2.op == .add or next2.op == .sub or next2.op == .bit_or or next2.op == .bit_xor) and
                                    next3.op == .ret and
                                    (next2.src1 == next_inst.dest or (next2.op != .sub and next2.src2 == next_inst.dest)) and
                                    next3.src1 == next2.dest and
                                    next_inst.dest != 0 and next_inst.dest < MAX_VREGS and
                                    next2.dest != 0 and next2.dest < MAX_VREGS and
                                    self.vreg_last_use[next_inst.dest] <= cur_pos + 3 and
                                    self.vreg_last_use[next2.dest] <= cur_pos + 3)
                                {
                                    const other_v = if (next2.src1 == next_inst.dest) next2.src2 else next2.src1;
                                    const other_phys = self.vregPhys(other_v);
                                    const other_is_c = other_v > 0 and other_v < MAX_VREGS and self.vreg_const_known[other_v];
                                    if (other_phys != null or other_is_c) {
                                        if (other_phys) |r| {
                                            self.emitBinRegReg(next2.op, 0, r);
                                        } else if (other_is_c) {
                                            const imm_c = self.vreg_const_imm[other_v];
                                            if (fitsI32NonMin(imm_c)) {
                                                const subop: u8 = switch (next2.op) {
                                                    .add => 0,
                                                    .bit_or => 1,
                                                    .sub => 5,
                                                    .bit_xor => 6,
                                                    else => 0,
                                                };
                                                self.emitAluRegImm32(subop, 0, @intCast(imm_c));
                                            } else {
                                                self.mov64imm(1, @bitCast(imm_c));
                                                self.emitBinRegReg(next2.op, 0, 1);
                                            }
                                        }
                                        self.emitEpilogueReturn();
                                        ii += 4;
                                        continue;
                                    }
                                }
                            }

                            if (next_inst.dest != 0) self.storeRegToVreg(0, next_inst.dest);
                            ii += 2;
                            continue;
                        }
                    }

                    // Self tail-call optimization: call self(...) followed immediately by ret dest
                    const is_self_call = (inst.callee_fn_idx == @as(i32, @intCast(f.ir_fn_idx))) or
                        eql(self.irFnNameByStr(inst.fn_name_start, inst.fn_name_len, inst.fn_source_id), fn_name);
                    if (inst.op == .call and next_inst.op == .ret and
                        (next_inst.src1 == inst.dest or next_inst.src1 == 0) and
                        is_self_call and inst.arg_count <= ARG_REGS.len)
                    {
                        self.compileSelfTailCall(inst, fi);
                        ii += 2;
                        continue;
                    }

                    // Fused call + binop + ret: call foo(...) -> add/sub/or/xor %rX, %rax -> ret
                    if (ii + 2 < blk.inst_count) {
                        const next2_inst = blk.insts[ii + 2];
                        if (inst.op == .call and
                            (next_inst.op == .add or next_inst.op == .sub or next_inst.op == .bit_or or next_inst.op == .bit_xor) and
                            next2_inst.op == .ret and
                            (next_inst.src1 == inst.dest or (next_inst.op != .sub and next_inst.src2 == inst.dest)) and
                            next2_inst.src1 == next_inst.dest and
                            inst.dest != 0 and inst.dest < MAX_VREGS and
                            next_inst.dest != 0 and next_inst.dest < MAX_VREGS and
                            self.vreg_last_use[inst.dest] <= cur_pos + 2 and
                            self.vreg_last_use[next_inst.dest] <= cur_pos + 2)
                        {
                            const other_v = if (next_inst.src1 == inst.dest) next_inst.src2 else next_inst.src1;
                            const other_phys = self.vregPhys(other_v);
                            const other_is_c = other_v > 0 and other_v < MAX_VREGS and self.vreg_const_known[other_v];
                            if (other_phys != null or other_is_c) {
                                const callee_fi = self.resolveCallTarget(inst) orelse {
                                    self.invalid_reference = true;
                                    return;
                                };
                                const stack_args: usize = if (inst.arg_count > 6) inst.arg_count - 6 else 0;
                                const stack_pad: u32 = if (stack_args % 2 == 1) 8 else 0;
                                self.subRspImm(stack_pad);
                                if (stack_args > 0) {
                                    var si: usize = inst.arg_count;
                                    while (si > 6) {
                                        si -= 1;
                                        self.loadVregToReg(inst.args[si], 0);
                                        self.pushReg(0);
                                    }
                                }
                                self.emitRegArgsLoad(&inst.args, @min(inst.arg_count, 6));
                                self.emitCallReloc(.fn_call, callee_fi);
                                self.addRspImm(@as(u32, @intCast(stack_args)) * 8 + stack_pad);
                                if (other_phys) |r| {
                                    self.emitBinRegReg(next_inst.op, 0, r);
                                } else if (other_is_c) {
                                    const imm = self.vreg_const_imm[other_v];
                                    if (fitsI32NonMin(imm)) {
                                        const subop: u8 = switch (next_inst.op) {
                                            .add => 0,
                                            .bit_or => 1,
                                            .sub => 5,
                                            .bit_xor => 6,
                                            else => 0,
                                        };
                                        self.emitAluRegImm32(subop, 0, @intCast(imm));
                                    } else {
                                        self.mov64imm(1, @bitCast(imm));
                                        self.emitBinRegReg(next_inst.op, 0, 1);
                                    }
                                }
                                self.emitEpilogueReturn();
                                ii += 3;
                                continue;
                            }
                        }
                    }
                }

                self.cur_inst_pos = cur_pos;
                self.compileIRInst(inst, @intCast(bi), fi);
                if (self.overflowed) return;
                ii += 1;
            }
        }

        // Emit out-of-line 64-bit division fallbacks so fast 32-bit division has zero taken jumps
        // Out-of-line region, same as the cold trap bodies: no inherited state.
        self.fp_pin_active = false;
        self.fpCacheDropAll(0xFFFF, 0xFFFF, true);
        for (self.deferred_div64[0..self.deferred_div64_count]) |dd| {
            self.relocs[dd.j_div64].target_id = self.code_len;
            if (!(dd.known_c and dd.known_imm != -1)) {
                // Guard hardware #DE on MIN_INT / -1: cmp rcx, -1; jne ok; mov r11, MIN_INT; cmp rax, r11; jne ok; ud2
                self.emitCmpRegImm32(1, -1);
                const j_ok1 = self.emitJccReloc(0x5, .code_offset, 0, fi);
                self.mov64imm(11, @bitCast(@as(i64, std.math.minInt(i64))));
                self.emit8(0x4C);
                self.emit8(0x39);
                self.emit8(0xD8); // cmp rax, r11
                const j_ok2 = self.emitJccReloc(0x5, .code_offset, 0, fi);
                self.emit8(0x0F);
                self.emit8(0x0B); // ud2
                const ok_pos = self.code_len;
                self.relocs[j_ok1].target_id = ok_pos;
                self.relocs[j_ok2].target_id = ok_pos;
            }
            self.emit8(0x48);
            self.emit8(0x99); // cqo
            self.emit8(0x48);
            self.emit8(0xF7);
            self.emit8(0xF9); // idiv rcx
            self.storeRegToVreg(dd.res_reg, dd.dest);
            _ = self.emitJmpReloc(.code_offset, dd.resume_pos, fi);
        }
        self.deferred_div64_count = 0;

        // Out-of-line trap bodies for the branchless fixed-array checks. Each is
        // reached by one not-taken `jae` on the hot path.
        for (self.deferred_bounds[0..self.deferred_bounds_count]) |db| {
            self.relocs[db.j_trap].target_id = self.code_len;
            self.emit8(0x0F);
            self.emit8(0x0B); // ud2
        }
        self.deferred_bounds_count = 0;

        var needs_fallback = true;
        if (ir_fn.block_count > 0) {
            const lb = &ir_fn.blocks[emit_order[ir_fn.block_count - 1]];
            if (lb.inst_count > 0) {
                const last_op = lb.insts[lb.inst_count - 1].op;
                if (last_op == .ret or last_op == .jump or last_op == .cond_jump or last_op == .unreachable_trap) {
                    needs_fallback = false;
                }
            }
        }
        if (needs_fallback) {
            self.xorReg(0, 0);
            self.emitEpilogueReturn();
        }

        self.cur_canary_active = false;
    }

    fn isCmpOp(op: IROp) bool {
        return switch (op) {
            .cmp_eq, .cmp_ne, .cmp_lt, .cmp_le, .cmp_gt, .cmp_ge, .ucmp_lt, .ucmp_le, .ucmp_gt, .ucmp_ge => true,
            else => false,
        };
    }

    fn cmpCc(op: IROp) u8 {
        return switch (op) {
            .cmp_eq => 0x4, // e / z
            .cmp_ne => 0x5, // ne / nz
            .cmp_lt => 0xC, // l
            .cmp_ge => 0xD, // ge
            .cmp_le => 0xE, // le
            .cmp_gt => 0xF, // g
            .ucmp_lt => 0x2, // b
            .ucmp_ge => 0x3, // ae
            .ucmp_le => 0x6, // be
            .ucmp_gt => 0x7, // a
            else => 0x4,
        };
    }

    /// The floating-point comparisons whose truth is a single condition code,
    /// in the encoding `emitJccReloc` takes. `ucomisdXmm` has already swapped
    /// the two "less than" flavours, so `gt` and `lt` are both "above" and `ge`
    /// and `le` both "above or equal", and both are false when ucomisd reports
    /// unordered. That is the IEEE behaviour the setcc spelling has, so a fused
    /// branch and a materialised bool agree on NaN.
    ///
    /// `fcmp_eq` and `fcmp_ne` are deliberately absent. Their truth is a
    /// combination of two flags - equal means ZF set *and* parity clear, because
    /// the unordered case sets both - which one jcc cannot express, and emitting
    /// two branches would undo the fallthrough layout the caller depends on.
    fn isFpBranchFusable(op: IROp) bool {
        return switch (op) {
            .fcmp_gt, .fcmp_lt, .fcmp_ge, .fcmp_le => true,
            else => false,
        };
    }

    fn fcmpBranchCc(op: IROp) u8 {
        return switch (op) {
            .fcmp_gt, .fcmp_lt => 0x7, // a
            .fcmp_ge, .fcmp_le => 0x3, // ae
            else => 0x7,
        };
    }

    fn swapCmpOp(op: IROp) IROp {
        return switch (op) {
            .cmp_lt => .cmp_gt,
            .cmp_gt => .cmp_lt,
            .cmp_le => .cmp_ge,
            .cmp_ge => .cmp_le,
            .ucmp_lt => .ucmp_gt,
            .ucmp_gt => .ucmp_lt,
            .ucmp_le => .ucmp_ge,
            .ucmp_ge => .ucmp_le,
            else => op,
        };
    }

    fn emitCmpOperands(self: *IRCodegen, op_in: IROp, v_lhs_in: u16, v_rhs_in: u16) IROp {
        var op = op_in;
        var v_lhs = v_lhs_in;
        var v_rhs = v_rhs_in;

        // Put immediate on RHS if LHS is an i32 constant and RHS is not
        if (v_lhs > 0 and v_lhs < MAX_VREGS and self.vreg_const_known[v_lhs] and fitsI32NonMin(self.vreg_const_imm[v_lhs]) and
            !(v_rhs > 0 and v_rhs < MAX_VREGS and self.vreg_const_known[v_rhs]))
        {
            const tmp = v_lhs;
            v_lhs = v_rhs;
            v_rhs = tmp;
            op = swapCmpOp(op);
        }

        if (v_rhs > 0 and v_rhs < MAX_VREGS and self.vreg_const_known[v_rhs] and fitsI32NonMin(self.vreg_const_imm[v_rhs])) {
            const imm: i32 = @intCast(self.vreg_const_imm[v_rhs]);
            if (self.vregPhys(v_lhs)) |rl| {
                if (imm == 0 and (op == .cmp_eq or op == .cmp_ne or op == .cmp_lt or op == .cmp_le or op == .cmp_gt or op == .cmp_ge)) {
                    self.emitRex(rl, rl);
                    self.emit8(0x85);
                    self.emitModRM(3, rl, rl);
                } else {
                    self.emitCmpRegImm32(rl, imm);
                }
                return op;
            }
            self.loadVregToReg(v_lhs, 0);
            if (imm == 0 and (op == .cmp_eq or op == .cmp_ne or op == .cmp_lt or op == .cmp_le or op == .cmp_gt or op == .cmp_ge)) {
                self.emitRex(0, 0);
                self.emit8(0x85);
                self.emitModRM(3, 0, 0);
            } else {
                self.emitCmpRegImm32(0, imm);
            }
            return op;
        }

        if (self.vregPhys(v_lhs)) |rl| {
            if (self.vregPhys(v_rhs)) |rr| {
                self.emitRex(rr, rl);
                self.emit8(0x39);
                self.emitModRM(3, rr, rl);
                return op;
            }
        }
        self.loadVregToReg(v_lhs, 0);
        self.loadVregToReg(v_rhs, 1);
        self.emit8(0x48);
        self.emit8(0x39);
        self.emit8(0xC8);
        return op;
    }

    fn compileFusedCmpBranch(self: *IRCodegen, cmp_inst: IRInst, br_inst: IRInst, cur_bi: u16, fi: u32) void {
        // Before the compare, not before the jump: a pinned loop's loads have to
        // sit ahead of the pair, because `cmp` and `jcc` only macro-fuse when
        // they are adjacent, and putting four loads between them costs the
        // preheader a fused branch on every outer iteration.
        self.fpEmitPinLoadsForBranch(cur_bi, br_inst);
        const eff_op = self.emitCmpOperands(cmp_inst.op, cmp_inst.src1, cmp_inst.src2);
        self.emitFusedBranchTail(cmpCc(eff_op), br_inst, cur_bi, fi);
    }

    /// The floating-point twin of compileFusedCmpBranch. ucomisd already leaves
    /// the flags the branch needs, so materialising a bool for it costs a setcc,
    /// a movzx, a store to the vreg home, a reload and a test before the jump -
    /// five instructions per iteration in a loop that only ever wanted to
    /// branch, which is most of what separates this emitter's inner loop from
    /// gcc's. The compare and the branch share one tail with the integer path so
    /// the two layouts cannot drift apart.
    fn compileFusedFcmpBranch(self: *IRCodegen, cmp_inst: IRInst, br_inst: IRInst, cur_bi: u16, fi: u32) void {
        self.fpEmitPinLoadsForBranch(cur_bi, br_inst);
        if (!self.fpEmitCompare(cmp_inst)) {
            self.fpHomeRepair(cmp_inst.src1);
            self.fpHomeRepair(cmp_inst.src2);
            self.emitUcomisdFromGprs(cmp_inst);
        }
        self.emitFusedBranchTail(fcmpBranchCc(cmp_inst.op), br_inst, cur_bi, fi);
    }

    /// The half of a fused compare-and-branch that depends only on the condition
    /// code: the shrink-wrapped early return, or the choice between branching on
    /// the condition and branching on its inverse so that the following block
    /// stays the fallthrough.
    fn emitFusedBranchTail(self: *IRCodegen, cc: u8, br_inst: IRInst, cur_bi: u16, fi: u32) void {
        if (self.cur_shrink_shared and cur_bi == 0) {
            const cont_bi = self.cur_shrink_cont_bi;
            if (br_inst.target_block == cont_bi) {
                _ = self.emitJccReloc(cc, .block, cont_bi, fi);
            } else {
                _ = self.emitJccReloc(cc ^ 1, .block, cont_bi, fi);
            }
            if (self.cur_shrink_ret_is_imm) {
                self.mov64imm(0, @bitCast(self.cur_shrink_ret_imm));
            } else if (self.cur_shrink_ret_vreg != 0) {
                const ir_fn = &self.ir.fns[fi];
                for (0..ir_fn.param_count) |pi| {
                    if (self.param_target_vreg[pi] == self.cur_shrink_ret_vreg) {
                        const r = ARG_REGS[pi];
                        if (r != 0) self.movRegReg(0, r);
                        break;
                    }
                }
            }
            self.emit8(0xC3); // ret
            return;
        }
        if (br_inst.target_block == self.cur_next_emit_bi) {
            _ = self.emitJccReloc(cc ^ 1, .block, br_inst.alt_block, fi);
        } else if (br_inst.alt_block == self.cur_next_emit_bi) {
            _ = self.emitJccReloc(cc, .block, br_inst.target_block, fi);
        } else {
            _ = self.emitJccReloc(cc, .block, br_inst.target_block, fi);
            _ = self.emitJmpReloc(.block, br_inst.alt_block, fi);
        }
    }

    fn emitRegArgsLoad(self: *IRCodegen, args: []const u16, count: usize) void {
        if (count == 0) return;
        const n = @min(count, ARG_REGS.len);
        if (n == 1) {
            self.loadVregToReg(args[0], ARG_REGS[0]);
            return;
        }
        // Check whether direct sequential loads clobber any later argument's source register
        var has_conflict = false;
        for (0..n) |i| {
            for (i + 1..n) |j| {
                if (self.vregPhys(args[j])) |pj| {
                    if (pj == ARG_REGS[i]) {
                        has_conflict = true;
                        break;
                    }
                }
            }
            if (has_conflict) break;
        }
        if (!has_conflict) {
            for (0..n) |i| {
                self.loadVregToReg(args[i], ARG_REGS[i]);
            }
            return;
        }
        var ai: i32 = @intCast(n);
        while (ai > 0) {
            ai -= 1;
            self.loadVregToReg(args[@intCast(ai)], 0);
            self.pushReg(0);
        }
        for (0..n) |ri| {
            self.popReg(ARG_REGS[ri]);
        }
    }

    fn compileSelfTailCall(self: *IRCodegen, inst: IRInst, fi: u32) void {
        const f = &self.fns[fi];
        const ir_fn = &self.ir.fns[f.ir_fn_idx];
        const n = @min(inst.arg_count, ir_fn.param_count);
        var all_reg_only = (n > 0 and n <= 6 and n == ir_fn.param_count);
        if (all_reg_only) {
            for (0..n) |pi| {
                if (!self.param_reg_only[pi] or self.vregPhys(self.param_target_vreg[pi]) == null) {
                    all_reg_only = false;
                    break;
                }
            }
        }
        if (all_reg_only) {
            var target_regs: [6]u8 = undefined;
            for (0..n) |pi| {
                target_regs[pi] = self.vregPhys(self.param_target_vreg[pi]).?;
            }
            if (n == 1) {
                self.loadVregToReg(inst.args[0], target_regs[0]);
            } else {
                var has_conflict = false;
                for (0..n) |i| {
                    for (i + 1..n) |j| {
                        if (self.vregPhys(inst.args[j])) |pj| {
                            if (pj == target_regs[i]) {
                                has_conflict = true;
                                break;
                            }
                        }
                    }
                    if (has_conflict) break;
                }
                if (!has_conflict) {
                    for (0..n) |i| {
                        self.loadVregToReg(inst.args[i], target_regs[i]);
                    }
                } else {
                    var ai: i32 = @intCast(n);
                    while (ai > 0) {
                        ai -= 1;
                        self.loadVregToReg(inst.args[@intCast(ai)], 0);
                        self.pushReg(0);
                    }
                    for (0..n) |ri| {
                        self.popReg(target_regs[ri]);
                    }
                }
            }
            _ = self.emitJmpReloc(.block, 0, fi);
            return;
        }
        self.emitRegArgsLoad(&inst.args, inst.arg_count);
        _ = self.emitJmpReloc(.fn_tail, fi, fi);
    }

    fn resolveCallTarget(self: *const IRCodegen, inst: IRInst) ?u32 {
        if (inst.callee_fn_idx >= 0) {
            const target_ir_idx: u32 = @intCast(inst.callee_fn_idx);
            for (0..self.fn_count) |i| {
                if (self.fns[i].ir_fn_idx == target_ir_idx) return @intCast(i);
            }
        }
        const callee_name = self.irFnNameByStr(inst.fn_name_start, inst.fn_name_len, inst.fn_source_id);
        return self.findFn(callee_name);
    }

    /// Emit a YMM reduction for dot IR that explicitly permits reassociation.
    /// Two independent accumulators process eight values per iteration; the
    /// caller selects this only after AVX2 and OS-managed YMM state are proven.
    /// Exact-order automatic dot loops deliberately use the sequential helper.
    fn emitVecDotAvxLoop(self: *IRCodegen, fi: u32, use_fma: bool) u32 {
        self.emit8(0xC5);
        self.emit8(0xFD);
        self.emit8(0x57);
        self.emit8(0xC0); // vxorpd ymm0,ymm0,ymm0
        self.emit8(0xC5);
        self.emit8(0xF5);
        self.emit8(0x57);
        self.emit8(0xC9); // vxorpd ymm1,ymm1,ymm1
        const loop = self.code_len;
        self.emit8(0x48);
        self.emit8(0x83);
        self.emit8(0xF9);
        self.emit8(0x08); // cmp rcx,8
        const tail = self.emitJccReloc(0x2, .code_offset, 0, fi);
        self.emit8(0xC5);
        self.emit8(0xFD);
        self.emit8(0x10);
        self.emit8(0x17); // vmovupd ymm2,[rdi]
        self.emit8(0xC5);
        self.emit8(0xFD);
        self.emit8(0x10);
        self.emit8(0x5F);
        self.emit8(0x20); // vmovupd ymm3,[rdi+32]
        if (use_fma) {
            self.emit8(0xC4);
            self.emit8(0xE2);
            self.emit8(0xED);
            self.emit8(0xB8);
            self.emit8(0x06); // vfmadd231pd ymm0,ymm2,[rsi]
            self.emit8(0xC4);
            self.emit8(0xE2);
            self.emit8(0xE5);
            self.emit8(0xB8);
            self.emit8(0x4E);
            self.emit8(0x20); // vfmadd231pd ymm1,ymm3,[rsi+32]
        } else {
            self.emit8(0xC5);
            self.emit8(0xED);
            self.emit8(0x59);
            self.emit8(0x16); // vmulpd ymm2,ymm2,[rsi]
            self.emit8(0xC5);
            self.emit8(0xFD);
            self.emit8(0x58);
            self.emit8(0xC2); // vaddpd ymm0,ymm0,ymm2
            self.emit8(0xC5);
            self.emit8(0xE5);
            self.emit8(0x59);
            self.emit8(0x5E);
            self.emit8(0x20); // vmulpd ymm3,ymm3,[rsi+32]
            self.emit8(0xC5);
            self.emit8(0xF5);
            self.emit8(0x58);
            self.emit8(0xCB); // vaddpd ymm1,ymm1,ymm3
        }
        self.emit8(0x48);
        self.emit8(0x83);
        self.emit8(0xC7);
        self.emit8(0x40); // add rdi,64
        self.emit8(0x48);
        self.emit8(0x83);
        self.emit8(0xC6);
        self.emit8(0x40); // add rsi,64
        self.emit8(0x48);
        self.emit8(0x83);
        self.emit8(0xE9);
        self.emit8(0x08); // sub rcx,8
        _ = self.emitJmpReloc(.code_offset, loop, fi);
        self.relocs[tail].target_id = self.code_len;
        self.emit8(0xC5);
        self.emit8(0xFD);
        self.emit8(0x58);
        self.emit8(0xC1); // vaddpd ymm0,ymm0,ymm1
        self.emit8(0xC4);
        self.emit8(0xE3);
        self.emit8(0x7D);
        self.emit8(0x19);
        self.emit8(0xC1);
        self.emit8(0x01); // vextractf128 xmm1,ymm0,1
        self.emit8(0xC5);
        self.emit8(0xF9);
        self.emit8(0x58);
        self.emit8(0xC1); // vaddpd xmm0,xmm0,xmm1
        self.emit8(0xC5);
        self.emit8(0xF9);
        self.emit8(0x7C);
        self.emit8(0xC0); // vhaddpd xmm0,xmm0,xmm0
        self.emit8(0xC5);
        self.emit8(0xF8);
        self.emit8(0x77); // vzeroupper
        return self.emitJmpReloc(.code_offset, 0, fi);
    }

    /// Emit exact, elementwise f64 addition for the native auto-vectorizer.
    /// The complete spans are checked first. Forward overlap is kept scalar so
    /// each lane observes the same earlier writes as the source loop.
    fn emitVecAdd(self: *IRCodegen, inst: IRInst, fi: u32) void {
        if (inst.arg_count != 4) {
            self.invalid_reference = true;
            return;
        }
        self.emitRegArgsLoad(&inst.args, 4); // rdi=dst, rsi=a, rdx=b, rcx=n
        self.emitBytes(&[_]u8{ 0x48, 0x85, 0xC9 }); // test rcx,rcx
        const no_elements = self.emitJccReloc(0xE, .code_offset, 0, fi); // jle -> zero result
        self.mov64imm(0, 0x0FFF_FFFF_FFFF_FFFF);
        self.emitBytes(&[_]u8{ 0x48, 0x39, 0xC1 }); // cmp rcx,rax
        const span_ok = self.emitJccReloc(0x6, .code_offset, 0, fi); // jbe
        self.emitBytes(&[_]u8{ 0x0F, 0x0B }); // ud2: n*8 cannot be represented
        self.relocs[span_ok].target_id = self.code_len;
        inline for (0..3) |ai| {
            self.loadVregToReg(inst.args[3], 1);
            self.emitBytes(&[_]u8{ 0x48, 0xC1, 0xE1, 0x03 }); // shl rcx,3
            self.loadVregToReg(inst.args[ai], 0);
            self.emitCheckPtrSpanCachedRegs(0, 1);
        }
        self.emitRegArgsLoad(&inst.args, 4);
        // byte_count = n*8. If dst begins inside a source span at a higher
        // address, scalar forward order is observable and must be retained.
        self.movRegReg(8, 1);
        self.emitBytes(&[_]u8{ 0x49, 0xC1, 0xE0, 0x03 }); // shl r8,3
        var overlap_fallbacks: [2]?u32 = .{ null, null };
        self.emitBytes(&[_]u8{ 0x48, 0x39, 0xF7 }); // cmp rdi,rsi
        const dst_before_a = self.emitJccReloc(0x6, .code_offset, 0, fi); // jbe next source
        self.movRegReg(0, 7);
        self.emitBytes(&[_]u8{ 0x48, 0x29, 0xF0 }); // sub rax,rsi
        self.emitBytes(&[_]u8{ 0x4C, 0x39, 0xC0 }); // cmp rax,r8
        overlap_fallbacks[0] = self.emitJccReloc(0x2, .code_offset, 0, fi); // jb scalar
        self.relocs[dst_before_a].target_id = self.code_len;
        self.emitBytes(&[_]u8{ 0x48, 0x39, 0xD7 }); // cmp rdi,rdx
        const dst_before_b = self.emitJccReloc(0x6, .code_offset, 0, fi); // jbe vector
        self.movRegReg(0, 7);
        self.emitBytes(&[_]u8{ 0x48, 0x29, 0xD0 }); // sub rax,rdx
        self.emitBytes(&[_]u8{ 0x4C, 0x39, 0xC0 }); // cmp rax,r8
        overlap_fallbacks[1] = self.emitJccReloc(0x2, .code_offset, 0, fi); // jb scalar
        self.relocs[dst_before_b].target_id = self.code_len;

        if (self.cpu_simd_dispatch) {
            // The shared CPU probe enables this only when AVX2 and OS YMM state
            // are both available; SSE2 below remains the portable x86-64 path.
            self.emitBytes(&[_]u8{ 0x80, 0x3C, 0x25 });
            self.emit32(@intCast(DATA_VADDR + 0xB8));
            self.emit8(0); // cmp byte [avx2_state], 0
            const no_avx2 = self.emitJccReloc(0x4, .code_offset, 0, fi); // jz SSE2
            const avx_loop = self.code_len;
            self.emitBytes(&[_]u8{ 0x48, 0x83, 0xF9, 0x08 }); // cmp rcx,8
            const avx_tail = self.emitJccReloc(0x2, .code_offset, 0, fi); // jb vzeroupper
            self.emitBytes(&[_]u8{ 0xC5, 0xFD, 0x10, 0x06 }); // vmovupd ymm0,[rsi]
            self.emitBytes(&[_]u8{ 0xC5, 0xFD, 0x58, 0x02 }); // vaddpd ymm0,ymm0,[rdx]
            self.emitBytes(&[_]u8{ 0xC5, 0xFD, 0x11, 0x07 }); // vmovupd [rdi],ymm0
            self.emitBytes(&[_]u8{ 0xC5, 0xFD, 0x10, 0x4E, 0x20 }); // vmovupd ymm1,[rsi+32]
            self.emitBytes(&[_]u8{ 0xC5, 0xF5, 0x58, 0x4A, 0x20 }); // vaddpd ymm1,ymm1,[rdx+32]
            self.emitBytes(&[_]u8{ 0xC5, 0xFD, 0x11, 0x4F, 0x20 }); // vmovupd [rdi+32],ymm1
            self.emitBytes(&[_]u8{ 0x48, 0x83, 0xC7, 0x40 }); // add rdi,64
            self.emitBytes(&[_]u8{ 0x48, 0x83, 0xC6, 0x40 }); // add rsi,64
            self.emitBytes(&[_]u8{ 0x48, 0x83, 0xC2, 0x40 }); // add rdx,64
            self.emitBytes(&[_]u8{ 0x48, 0x83, 0xE9, 0x08 }); // sub rcx,8
            _ = self.emitJmpReloc(.code_offset, avx_loop, fi);
            self.relocs[avx_tail].target_id = self.code_len;
            self.emitBytes(&[_]u8{ 0xC5, 0xF8, 0x77 }); // vzeroupper
            const avx_to_sse = self.emitJmpReloc(.code_offset, 0, fi);
            const sse_entry = self.code_len;
            self.relocs[no_avx2].target_id = sse_entry;
            self.relocs[avx_to_sse].target_id = sse_entry;
        }

        const sse_loop = self.code_len;
        self.emitBytes(&[_]u8{ 0x48, 0x83, 0xF9, 0x02 }); // cmp rcx,2
        const sse_tail = self.emitJccReloc(0x2, .code_offset, 0, fi); // jb scalar
        self.emitBytes(&[_]u8{ 0x66, 0x0F, 0x10, 0x06 }); // movupd xmm0,[rsi]
        self.emitBytes(&[_]u8{ 0x66, 0x0F, 0x58, 0x02 }); // addpd xmm0,[rdx]
        self.emitBytes(&[_]u8{ 0x66, 0x0F, 0x11, 0x07 }); // movupd [rdi],xmm0
        self.emitBytes(&[_]u8{ 0x48, 0x83, 0xC7, 0x10 }); // add rdi,16
        self.emitBytes(&[_]u8{ 0x48, 0x83, 0xC6, 0x10 }); // add rsi,16
        self.emitBytes(&[_]u8{ 0x48, 0x83, 0xC2, 0x10 }); // add rdx,16
        self.emitBytes(&[_]u8{ 0x48, 0x83, 0xE9, 0x02 }); // sub rcx,2
        _ = self.emitJmpReloc(.code_offset, sse_loop, fi);

        const scalar_loop = self.code_len;
        self.relocs[sse_tail].target_id = scalar_loop;
        for (overlap_fallbacks) |reloc| {
            if (reloc) |j| self.relocs[j].target_id = scalar_loop;
        }
        self.emitBytes(&[_]u8{ 0x48, 0x85, 0xC9 }); // test rcx,rcx
        const scalar_empty = self.emitJccReloc(0x4, .code_offset, 0, fi); // jz done
        self.emitBytes(&[_]u8{ 0xF2, 0x0F, 0x10, 0x06 }); // movsd xmm0,[rsi]
        self.emitBytes(&[_]u8{ 0xF2, 0x0F, 0x58, 0x02 }); // addsd xmm0,[rdx]
        self.emitBytes(&[_]u8{ 0xF2, 0x0F, 0x11, 0x07 }); // movsd [rdi],xmm0
        self.emitBytes(&[_]u8{ 0x48, 0x83, 0xC7, 0x08 }); // add rdi,8
        self.emitBytes(&[_]u8{ 0x48, 0x83, 0xC6, 0x08 }); // add rsi,8
        self.emitBytes(&[_]u8{ 0x48, 0x83, 0xC2, 0x08 }); // add rdx,8
        self.emitBytes(&[_]u8{ 0x48, 0xFF, 0xC9 }); // dec rcx
        _ = self.emitJmpReloc(.code_offset, scalar_loop, fi);
        const done = self.code_len;
        self.relocs[no_elements].target_id = done;
        self.relocs[scalar_empty].target_id = done;
        self.xorReg(0, 0);
        if (inst.dest != 0) self.storeRegToVreg(0, inst.dest);
    }

    /// Emit the compiler-generated Noema shifted-exp/store/source-order-sum
    /// operation. AVX2 and AVX-512 lanes use the same range reduction and
    /// Horner steps as nv3_exp; each lane is then added to the scalar
    /// accumulator in source order so the helper remains bit-identical to its
    /// original loop.
    fn emitVecExpSum(self: *IRCodegen, inst: IRInst, fi: u32) void {
        if (inst.arg_count != 4) {
            self.invalid_reference = true;
            return;
        }
        const exp_fi = self.resolveCallTarget(inst) orelse {
            self.invalid_reference = true;
            return;
        };

        // A non-positive trip count has no accesses and returns the zero seed.
        self.emitRegArgsLoad(&inst.args, 4); // rdi=src, rsi=dst, rdx=shift bits, rcx=n
        self.emitBytes(&[_]u8{ 0x48, 0x85, 0xC9 }); // test rcx,rcx
        const no_elements = self.emitJccReloc(0xE, .code_offset, 0, fi); // jle

        // n*8 must fit in a positive signed byte span before either full-span
        // check is called. The vectorizer's dispatch uses the stricter 2^59 cap.
        self.mov64imm(0, 0x0FFF_FFFF_FFFF_FFFF);
        self.emitBytes(&[_]u8{ 0x48, 0x39, 0xC1 }); // cmp rcx,rax
        const span_ok = self.emitJccReloc(0x6, .code_offset, 0, fi); // jbe
        self.emitBytes(&[_]u8{ 0x0F, 0x0B }); // ud2
        self.relocs[span_ok].target_id = self.code_len;
        self.emitBytes(&[_]u8{ 0x48, 0xC1, 0xE1, 0x03 }); // shl rcx,3
        self.loadVregToReg(inst.args[0], 0);
        self.emitCheckPtrSpanCachedRegs(0, 1);
        self.loadVregToReg(inst.args[1], 0);
        self.emitCheckPtrSpanCachedRegs(0, 1);
        self.emitRegArgsLoad(&inst.args, 4);

        // Preserve every callee-saved register used below. The extra r10 push
        // keeps rsp 16-byte aligned for the scalar nv3_exp call.
        self.pushReg(3);
        self.pushReg(12);
        self.pushReg(13);
        self.pushReg(14);
        self.pushReg(15);
        self.pushReg(10);
        self.movRegReg(12, 7); // r12=src
        self.movRegReg(13, 6); // r13=dst
        self.movRegReg(14, 1); // r14=n
        self.movRegReg(15, 2); // r15=shift bits
        self.xorReg(3, 3); // rbx=running sum bits

        var no_avx512: ?u32 = null;
        var short_avx512: ?u32 = null;
        var avx512_overlap_scalar: ?u32 = null;
        var avx512_to_scalar: ?u32 = null;
        if (self.cpu_simd_dispatch) {
            // AVX-512F handles eight exponentials per iteration. Keep short
            // tails on the established AVX2 path; the XCR0/CPUID flag is set
            // only when the OS saves the complete opmask and ZMM state.
            self.emitBytes(&[_]u8{ 0x80, 0x3C, 0x25 });
            self.emit32(@intCast(DATA_VADDR + 0xBA));
            self.emit8(0);
            no_avx512 = self.emitJccReloc(0x4, .code_offset, 0, fi); // jz AVX2
            self.emitBytes(&[_]u8{ 0x49, 0x83, 0xFE, 0x10 }); // cmp r14,16
            short_avx512 = self.emitJccReloc(0x2, .code_offset, 0, fi); // jb AVX2

            // Match the scalar forward-update order for overlapping ranges.
            self.emitBytes(&[_]u8{ 0x4D, 0x39, 0xE5 }); // cmp r13,r12
            const avx512_ordered = self.emitJccReloc(0x6, .code_offset, 0, fi); // jbe vector
            self.emitBytes(&[_]u8{ 0x4C, 0x89, 0xE8 }); // mov rax,r13
            self.emitBytes(&[_]u8{ 0x4C, 0x29, 0xE0 }); // sub rax,r12
            self.emitBytes(&[_]u8{ 0x4C, 0x89, 0xF2 }); // mov rdx,r14
            self.emitBytes(&[_]u8{ 0x48, 0xC1, 0xE2, 0x03 }); // shl rdx,3
            self.emitBytes(&[_]u8{ 0x48, 0x39, 0xD0 }); // cmp rax,rdx
            avx512_overlap_scalar = self.emitJccReloc(0x2, .code_offset, 0, fi); // jb scalar
            self.relocs[avx512_ordered].target_id = self.code_len;

            self.movqGprToXmm(0, 15);
            self.emitBytes(&[_]u8{ 0x62, 0xF2, 0xFD, 0x48, 0x19, 0xC0 }); // vbroadcastsd zmm0,xmm0
            self.emitBytes(&[_]u8{ 0x66, 0x0F, 0x57, 0xFF }); // xorpd xmm7,xmm7 (ordered scalar sum)
            self.leaRipRodataOffset(11, self.exp_sum_consts_rodata_off);

            const avx512_loop = self.code_len;
            self.emitBytes(&[_]u8{ 0x49, 0x83, 0xFE, 0x08 }); // cmp r14,8
            const avx512_tail = self.emitJccReloc(0x2, .code_offset, 0, fi); // jb tail
            self.emitBytes(&[_]u8{ 0x62, 0xD1, 0xFD, 0x48, 0x10, 0x0C, 0x24 }); // vmovupd zmm1,[r12]
            self.emitBytes(&[_]u8{ 0x62, 0xF1, 0xF5, 0x48, 0x5C, 0xC8 }); // vsubpd zmm1,zmm1,zmm0
            self.emitBytes(&[_]u8{ 0x62, 0xD2, 0xFD, 0x48, 0x19, 0x73, 0x01 }); // vbroadcastsd zmm6,[r11+8]
            self.emitBytes(&[_]u8{ 0x62, 0xF1, 0xF5, 0x48, 0xC2, 0xCE, 0x12 }); // vcmple_oqpd k1,zmm1,zmm6
            self.emitBytes(&[_]u8{ 0x62, 0xD2, 0xFD, 0x48, 0x19, 0x73, 0x02 }); // vbroadcastsd zmm6,[r11+16]
            self.emitBytes(&[_]u8{ 0x62, 0xF1, 0xF5, 0x48, 0xC2, 0xD6, 0x1D }); // vcmpge_oqpd k2,zmm1,zmm6
            self.emitBytes(&[_]u8{ 0x62, 0xD2, 0xFD, 0x48, 0x19, 0x33 }); // vbroadcastsd zmm6,[r11]
            self.emitBytes(&[_]u8{ 0x62, 0xF1, 0xF5, 0x48, 0x5E, 0xD6 }); // vdivpd zmm2,zmm1,zmm6
            self.emitBytes(&[_]u8{ 0x62, 0xF1, 0xFD, 0x48, 0xE6, 0xDA }); // vcvttpd2dq ymm3,zmm2
            self.emitBytes(&[_]u8{ 0x62, 0xF1, 0x7E, 0x48, 0xE6, 0xD3 }); // vcvtdq2pd zmm2,ymm3
            self.emitBytes(&[_]u8{ 0x62, 0xF1, 0xED, 0x48, 0x59, 0xD6 }); // vmulpd zmm2,zmm2,zmm6
            self.emitBytes(&[_]u8{ 0x62, 0xF1, 0xF5, 0x48, 0x5C, 0xCA }); // vsubpd zmm1,zmm1,zmm2
            self.emitBytes(&[_]u8{ 0x62, 0xF2, 0x7D, 0x48, 0x25, 0xE3 }); // vpmovsxdq zmm4,ymm3
            self.emitBytes(&[_]u8{ 0x62, 0xD2, 0xFD, 0x48, 0x59, 0x6B, 0x10 }); // vpbroadcastq zmm5,[r11+128]
            self.emitBytes(&[_]u8{ 0x62, 0xF1, 0xDD, 0x48, 0xD4, 0xE5 }); // vpaddq zmm4,zmm4,zmm5
            self.emitBytes(&[_]u8{ 0x62, 0xF1, 0xDD, 0x48, 0x73, 0xF4, 0x34 }); // vpsllq zmm4,zmm4,52

            self.emitBytes(&[_]u8{ 0x62, 0xD2, 0xFD, 0x48, 0x19, 0x6B, 0x03 }); // vbroadcastsd zmm5,[r11+24]
            self.emitBytes(&[_]u8{ 0x62, 0xF1, 0xD5, 0x48, 0x59, 0xE9 }); // vmulpd zmm5,zmm5,zmm1
            var avx512_coeff_off: u8 = 4;
            while (avx512_coeff_off <= 15) : (avx512_coeff_off += 1) {
                self.emitBytes(&[_]u8{ 0x62, 0xD2, 0xFD, 0x48, 0x19, 0x73, avx512_coeff_off }); // vbroadcastsd zmm6,[r11+8*off]
                self.emitBytes(&[_]u8{ 0x62, 0xF1, 0xD5, 0x48, 0x58, 0xEE }); // vaddpd zmm5,zmm5,zmm6
                self.emitBytes(&[_]u8{ 0x62, 0xF1, 0xD5, 0x48, 0x59, 0xE9 }); // vmulpd zmm5,zmm5,zmm1
            }
            // Keep the same two explicit one coefficients and Horner order as nv3_exp.
            self.emitBytes(&[_]u8{ 0x62, 0xD2, 0xFD, 0x48, 0x19, 0x73, 0x11 }); // vbroadcastsd zmm6,[r11+136]
            self.emitBytes(&[_]u8{ 0x62, 0xF1, 0xD5, 0x48, 0x58, 0xEE }); // vaddpd zmm5,zmm5,zmm6
            self.emitBytes(&[_]u8{ 0x62, 0xF1, 0xD5, 0x48, 0x59, 0xE9 }); // vmulpd zmm5,zmm5,zmm1
            self.emitBytes(&[_]u8{ 0x62, 0xD2, 0xFD, 0x48, 0x19, 0x73, 0x11 }); // vbroadcastsd zmm6,[r11+136]
            self.emitBytes(&[_]u8{ 0x62, 0xF1, 0xD5, 0x48, 0x58, 0xEE }); // vaddpd zmm5,zmm5,zmm6
            self.emitBytes(&[_]u8{ 0x62, 0xF1, 0xD5, 0x48, 0x59, 0xEC }); // vmulpd zmm5,zmm5,zmm4
            self.emitBytes(&[_]u8{ 0x62, 0xF1, 0x4D, 0x48, 0xEF, 0xF6 }); // vpxord zmm6,zmm6,zmm6
            self.emitBytes(&[_]u8{ 0x62, 0xF1, 0xFD, 0x49, 0x28, 0xEE }); // vmovapd zmm5{k1},zmm6 (low clamp)
            self.emitBytes(&[_]u8{ 0x62, 0xD2, 0xFD, 0x48, 0x19, 0x73, 0x12 }); // vbroadcastsd zmm6,[r11+144]
            self.emitBytes(&[_]u8{ 0x62, 0xF1, 0xFD, 0x4A, 0x28, 0xEE }); // vmovapd zmm5{k2},zmm6 (high clamp)
            self.emitBytes(&[_]u8{ 0x62, 0xD1, 0xFD, 0x48, 0x11, 0x6D, 0x00 }); // vmovupd [r13],zmm5

            // Add all eight exponentials to the scalar accumulator in source order.
            self.emitBytes(&[_]u8{ 0xC5, 0xC3, 0x58, 0xFD }); // vaddsd xmm7,xmm7,xmm5 (lane 0)
            self.emitBytes(&[_]u8{ 0xC5, 0xD1, 0x15, 0xF5 }); // vunpckhpd xmm6,xmm5,xmm5 (lane 1)
            self.emitBytes(&[_]u8{ 0xC5, 0xC3, 0x58, 0xFE }); // vaddsd lane 1
            self.emitBytes(&[_]u8{ 0xC4, 0xE3, 0x7D, 0x19, 0xEE, 0x01 }); // vextractf128 xmm6,ymm5,1 (lane 2)
            self.emitBytes(&[_]u8{ 0xC5, 0xC3, 0x58, 0xFE }); // vaddsd lane 2
            self.emitBytes(&[_]u8{ 0xC5, 0xC9, 0x15, 0xF6 }); // vunpckhpd xmm6,xmm6,xmm6 (lane 3)
            self.emitBytes(&[_]u8{ 0xC5, 0xC3, 0x58, 0xFE }); // vaddsd lane 3
            self.emitBytes(&[_]u8{ 0x62, 0xF3, 0xFD, 0x48, 0x1B, 0xEE, 0x01 }); // vextractf64x4 ymm6,zmm5,1 (lanes 4..7)
            self.emitBytes(&[_]u8{ 0xC5, 0xC3, 0x58, 0xFE }); // vaddsd lane 4
            self.emitBytes(&[_]u8{ 0xC5, 0xC9, 0x15, 0xF6 }); // vunpckhpd xmm6,xmm6,xmm6 (lane 5)
            self.emitBytes(&[_]u8{ 0xC5, 0xC3, 0x58, 0xFE }); // vaddsd lane 5
            self.emitBytes(&[_]u8{ 0xC4, 0xE3, 0x7D, 0x19, 0xF6, 0x01 }); // vextractf128 xmm6,ymm6,1 (lane 6)
            self.emitBytes(&[_]u8{ 0xC5, 0xC3, 0x58, 0xFE }); // vaddsd lane 6
            self.emitBytes(&[_]u8{ 0xC5, 0xC9, 0x15, 0xF6 }); // vunpckhpd xmm6,xmm6,xmm6 (lane 7)
            self.emitBytes(&[_]u8{ 0xC5, 0xC3, 0x58, 0xFE }); // vaddsd lane 7

            self.emitBytes(&[_]u8{ 0x49, 0x83, 0xC4, 0x40 }); // add r12,64
            self.emitBytes(&[_]u8{ 0x49, 0x83, 0xC5, 0x40 }); // add r13,64
            self.emitBytes(&[_]u8{ 0x49, 0x83, 0xEE, 0x08 }); // sub r14,8
            _ = self.emitJmpReloc(.code_offset, avx512_loop, fi);
            self.relocs[avx512_tail].target_id = self.code_len;
            self.movqXmmToGpr(3, 7); // preserve the source-order sum for the scalar tail
            self.emitBytes(&[_]u8{ 0xC5, 0xF8, 0x77 }); // vzeroupper
            avx512_to_scalar = self.emitJmpReloc(.code_offset, 0, fi);
        }

        var no_avx: ?u32 = null;
        var overlap_scalar: ?u32 = null;
        if (self.cpu_simd_dispatch) {
            const avx2_path = self.code_len;
            if (no_avx512) |reloc| self.relocs[reloc].target_id = avx2_path;
            if (short_avx512) |reloc| self.relocs[reloc].target_id = avx2_path;
            self.emitBytes(&[_]u8{ 0x80, 0x3C, 0x25 });
            self.emit32(@intCast(DATA_VADDR + 0xB8));
            self.emit8(0);
            no_avx = self.emitJccReloc(0x4, .code_offset, 0, fi); // jz scalar

            // If dst starts inside the unread suffix of src, retain forward
            // scalar order. In-place and dst-before-src are safe to vectorize.
            self.emitBytes(&[_]u8{ 0x4D, 0x39, 0xE5 }); // cmp r13,r12
            const ordered = self.emitJccReloc(0x6, .code_offset, 0, fi); // jbe vector
            self.emitBytes(&[_]u8{ 0x4C, 0x89, 0xE8 }); // mov rax,r13
            self.emitBytes(&[_]u8{ 0x4C, 0x29, 0xE0 }); // sub rax,r12
            self.emitBytes(&[_]u8{ 0x4C, 0x89, 0xF2 }); // mov rdx,r14
            self.emitBytes(&[_]u8{ 0x48, 0xC1, 0xE2, 0x03 }); // shl rdx,3
            self.emitBytes(&[_]u8{ 0x48, 0x39, 0xD0 }); // cmp rax,rdx
            overlap_scalar = self.emitJccReloc(0x2, .code_offset, 0, fi); // jb scalar
            self.relocs[ordered].target_id = self.code_len;

            self.movqGprToXmm(0, 15);
            self.emitBytes(&[_]u8{ 0xC4, 0xE2, 0x7D, 0x19, 0xC0 }); // vbroadcastsd ymm0,xmm0
            self.emitBytes(&[_]u8{ 0xC5, 0xC1, 0x57, 0xFF }); // vxorpd xmm7,xmm7,xmm7
            self.leaRipRodataOffset(11, self.exp_sum_consts_rodata_off);

            const vector_loop = self.code_len;
            self.emitBytes(&[_]u8{ 0x49, 0x83, 0xFE, 0x04 }); // cmp r14,4
            const vector_done = self.emitJccReloc(0x2, .code_offset, 0, fi); // jb
            self.emitBytes(&[_]u8{ 0xC4, 0xC1, 0x7D, 0x10, 0x0C, 0x24 }); // vmovupd ymm1,[r12]
            self.emitBytes(&[_]u8{ 0xC5, 0xF5, 0x5C, 0xC8 }); // vsubpd ymm1,ymm1,ymm0
            self.emitBytes(&[_]u8{ 0xC4, 0xC2, 0x7D, 0x19, 0x73, 0x08 }); // vbroadcastsd ymm6,[r11+8]
            self.emitBytes(&[_]u8{ 0xC5, 0x75, 0xC2, 0xC6, 0x12 }); // vcmple_oqpd ymm8,ymm1,ymm6
            self.emitBytes(&[_]u8{ 0xC4, 0xC2, 0x7D, 0x19, 0x73, 0x10 }); // vbroadcastsd ymm6,[r11+16]
            self.emitBytes(&[_]u8{ 0xC5, 0x75, 0xC2, 0xCE, 0x1D }); // vcmpge_oqpd ymm9,ymm1,ymm6
            self.emitBytes(&[_]u8{ 0xC4, 0xC2, 0x7D, 0x19, 0x33 }); // vbroadcastsd ymm6,[r11]
            self.emitBytes(&[_]u8{ 0xC5, 0xF5, 0x5E, 0xD6 }); // vdivpd ymm2,ymm1,ymm6
            self.emitBytes(&[_]u8{ 0xC5, 0xFD, 0xE6, 0xDA }); // vcvttpd2dq xmm3,ymm2
            self.emitBytes(&[_]u8{ 0xC5, 0xFE, 0xE6, 0xD3 }); // vcvtdq2pd ymm2,xmm3
            self.emitBytes(&[_]u8{ 0xC5, 0xED, 0x59, 0xD6 }); // vmulpd ymm2,ymm2,ymm6
            self.emitBytes(&[_]u8{ 0xC5, 0xF5, 0x5C, 0xCA }); // vsubpd ymm1,ymm1,ymm2
            self.emitBytes(&[_]u8{ 0xC4, 0xE2, 0x7D, 0x25, 0xE3 }); // vpmovsxdq ymm4,xmm3
            self.emitBytes(&[_]u8{ 0xC4, 0xC2, 0x7D, 0x59, 0xAB, 0x80, 0x00, 0x00, 0x00 }); // vpbroadcastq ymm5,[r11+128]
            self.emitBytes(&[_]u8{ 0xC5, 0xDD, 0xD4, 0xE5 }); // vpaddq ymm4,ymm4,ymm5
            self.emitBytes(&[_]u8{ 0xC5, 0xDD, 0x73, 0xF4, 0x34 }); // vpsllq ymm4,ymm4,52

            self.emitBytes(&[_]u8{ 0xC4, 0xC2, 0x7D, 0x19, 0x6B, 0x18 }); // vbroadcastsd ymm5,[r11+24]
            self.emitBytes(&[_]u8{ 0xC5, 0xD5, 0x59, 0xE9 }); // vmulpd ymm5,ymm5,ymm1
            var coeff_off: u8 = 32;
            while (coeff_off <= 120) : (coeff_off += 8) {
                self.emitBytes(&[_]u8{ 0xC4, 0xC2, 0x7D, 0x19, 0x73, coeff_off }); // vbroadcastsd ymm6,[r11+off]
                self.emitBytes(&[_]u8{ 0xC5, 0xD5, 0x58, 0xEE }); // vaddpd ymm5,ymm5,ymm6
                self.emitBytes(&[_]u8{ 0xC5, 0xD5, 0x59, 0xE9 }); // vmulpd ymm5,ymm5,ymm1
            }
            // nv3_exp ends its Horner polynomial with p = 1 + r*p, then
            // sum = 1 + r*p. The two explicit one coefficients are both needed.
            self.emitBytes(&[_]u8{ 0xC4, 0xC2, 0x7D, 0x19, 0xB3, 0x88, 0x00, 0x00, 0x00 }); // vbroadcastsd ymm6,[r11+136]
            self.emitBytes(&[_]u8{ 0xC5, 0xD5, 0x58, 0xEE }); // vaddpd ymm5,ymm5,ymm6
            self.emitBytes(&[_]u8{ 0xC5, 0xD5, 0x59, 0xE9 }); // vmulpd ymm5,ymm5,ymm1
            self.emitBytes(&[_]u8{ 0xC4, 0xC2, 0x7D, 0x19, 0xB3, 0x88, 0x00, 0x00, 0x00 }); // vbroadcastsd ymm6,[r11+136]
            self.emitBytes(&[_]u8{ 0xC5, 0xD5, 0x58, 0xEE }); // vaddpd ymm5,ymm5,ymm6
            self.emitBytes(&[_]u8{ 0xC5, 0xD5, 0x59, 0xEC }); // vmulpd ymm5,ymm5,ymm4
            self.emitBytes(&[_]u8{ 0xC5, 0xBD, 0x55, 0xED }); // vandnpd ymm5,ymm8,ymm5
            self.emitBytes(&[_]u8{ 0xC4, 0xC2, 0x7D, 0x19, 0xB3, 0x90, 0x00, 0x00, 0x00 }); // vbroadcastsd ymm6,[r11+144]
            self.emitBytes(&[_]u8{ 0xC4, 0xE3, 0x55, 0x4B, 0xEE, 0x90 }); // vblendvpd ymm5,ymm5,ymm6,ymm9
            self.emitBytes(&[_]u8{ 0xC4, 0xC1, 0x7D, 0x11, 0x6D, 0x00 }); // vmovupd [r13],ymm5

            // Accumulate one lane at a time, in the exact order used by the
            // source loop; a horizontal reduction would alter sum_exp bits.
            self.emitBytes(&[_]u8{ 0xC5, 0xC3, 0x58, 0xFD }); // vaddsd xmm7,xmm7,xmm5
            self.emitBytes(&[_]u8{ 0xC5, 0xD1, 0x15, 0xF5 }); // vunpckhpd xmm6,xmm5,xmm5
            self.emitBytes(&[_]u8{ 0xC5, 0xC3, 0x58, 0xFE }); // vaddsd xmm7,xmm7,xmm6
            self.emitBytes(&[_]u8{ 0xC4, 0xE3, 0x7D, 0x19, 0xEE, 0x01 }); // vextractf128 xmm6,ymm5,1
            self.emitBytes(&[_]u8{ 0xC5, 0xC3, 0x58, 0xFE }); // vaddsd xmm7,xmm7,xmm6
            self.emitBytes(&[_]u8{ 0xC5, 0xC9, 0x15, 0xF6 }); // vunpckhpd xmm6,xmm6,xmm6
            self.emitBytes(&[_]u8{ 0xC5, 0xC3, 0x58, 0xFE }); // vaddsd xmm7,xmm7,xmm6
            self.emitBytes(&[_]u8{ 0x49, 0x83, 0xC4, 0x20 }); // add r12,32
            self.emitBytes(&[_]u8{ 0x49, 0x83, 0xC5, 0x20 }); // add r13,32
            self.emitBytes(&[_]u8{ 0x49, 0x83, 0xEE, 0x04 }); // sub r14,4
            _ = self.emitJmpReloc(.code_offset, vector_loop, fi);
            self.relocs[vector_done].target_id = self.code_len;
            self.movqXmmToGpr(3, 7); // rbx=sum bits
            self.emitBytes(&[_]u8{ 0xC5, 0xF8, 0x77 }); // vzeroupper
        }

        const scalar_loop = self.code_len;
        if (no_avx) |reloc| self.relocs[reloc].target_id = scalar_loop;
        if (overlap_scalar) |reloc| self.relocs[reloc].target_id = scalar_loop;
        if (avx512_overlap_scalar) |reloc| self.relocs[reloc].target_id = scalar_loop;
        if (avx512_to_scalar) |reloc| self.relocs[reloc].target_id = scalar_loop;
        self.emitBytes(&[_]u8{ 0x4D, 0x85, 0xF6 }); // test r14,r14
        const scalar_done = self.emitJccReloc(0xE, .code_offset, 0, fi); // jle
        self.emitBytes(&[_]u8{ 0xF2, 0x41, 0x0F, 0x10, 0x04, 0x24 }); // movsd xmm0,[r12]
        self.movRegReg(0, 15);
        self.movqGprToXmm(1, 0);
        self.sse2ArithXmm(.fsub, 0, 1); // xmm0=src[i]-shift
        self.movqXmmToGpr(7, 0); // rdi=nv3_exp argument bits
        self.emitCallReloc(.fn_call, exp_fi);
        self.emitMemStoreDisp(13, 0, 0); // dst[i]=exp result bits in rax
        self.movqGprToXmm(1, 0);
        self.movqGprToXmm(0, 3);
        self.sse2ArithXmm(.fadd, 0, 1);
        self.movqXmmToGpr(3, 0); // rbx += e
        self.emitBytes(&[_]u8{ 0x49, 0x83, 0xC4, 0x08 }); // add r12,8
        self.emitBytes(&[_]u8{ 0x49, 0x83, 0xC5, 0x08 }); // add r13,8
        self.emitBytes(&[_]u8{ 0x49, 0xFF, 0xCE }); // dec r14
        _ = self.emitJmpReloc(.code_offset, scalar_loop, fi);
        self.relocs[scalar_done].target_id = self.code_len;
        self.movRegReg(0, 3); // rax=sum bits
        self.popReg(10);
        self.popReg(15);
        self.popReg(14);
        self.popReg(13);
        self.popReg(12);
        self.popReg(3);
        const result_ready = self.emitJmpReloc(.code_offset, 0, fi);
        self.relocs[no_elements].target_id = self.code_len;
        self.xorReg(0, 0);
        self.relocs[result_ready].target_id = self.code_len;
        if (inst.dest != 0) self.storeRegToVreg(0, inst.dest);
    }

    // ═══════════════════════════════════════════════════════════
    // IR instruction selection
    // ═══════════════════════════════════════════════════════════

    fn compileIRInst(self: *IRCodegen, inst: IRInst, cur_bi: u16, fi: u32) void {
        // Every xmm register is caller-saved, so nothing cached may survive an
        // op that can clobber the SSE file. This is the same op set the
        // allocator uses for `vreg_crosses_call`, which is what makes emptying
        // the cache here cost no code: a vreg live across this op is escaped, so
        // its GPR home is already current and the next read simply reloads.
        if (isCallClobberingOp(inst.op)) self.fpCacheDropAll(0xFFFF, 0xFFFF, true);
        switch (inst.op) {
            .const_int => {
                if (inst.dest > 0 and inst.dest < MAX_VREGS) {
                    if (self.vreg_elided_const[inst.dest]) return;
                    // A reused wide constant was already materialised at
                    // function entry into the register allocated for it; the
                    // defining instruction itself emits nothing. Re-emitting
                    // the `movabs` here would put it back inside the loop.
                    if (self.vreg_keep_const_reg[inst.dest]) return;
                }
                if (self.vregPhys(inst.dest)) |rd| {
                    self.mov64imm(rd, @bitCast(inst.imm));
                } else {
                    self.mov64imm(0, @bitCast(inst.imm));
                    self.storeRegToVreg(0, inst.dest);
                }
            },
            .fn_addr => {
                const target_fi = self.resolveCallTarget(inst) orelse {
                    self.invalid_reference = true;
                    return;
                };
                self.recordCfiTarget(target_fi);
                if (self.vregPhys(inst.dest)) |rd| {
                    self.leaRipFn(rd, target_fi);
                } else {
                    self.leaRipFn(0, target_fi);
                    self.storeRegToVreg(0, inst.dest);
                }
            },
            .const_str => {
                const str = self.ir.strings[self.ir.string_offsets[inst.str_idx]..][0..self.ir.string_lens[inst.str_idx]];
                const str_idx = self.addString(str);
                if (self.vregPhys(inst.dest)) |rd| {
                    self.leaRipRodata(rd, str_idx);
                } else {
                    self.leaRipRodata(0, str_idx);
                    self.storeRegToVreg(0, inst.dest);
                }
            },
            .copy => {
                if (inst.dest == 0) return;
                // A copy into a web is where a loop-carried value crosses a block
                // boundary or comes round the back edge. In the web's register it
                // costs the store to the destination's home and nothing else.
                if (self.fpWebCopy(inst)) return;
                self.fpHomeRepair(inst.src1);
                if (self.vregPhys(inst.dest)) |rd| {
                    self.loadVregToReg(inst.src1, rd);
                } else {
                    self.loadVregToReg(inst.src1, 0);
                    self.storeRegToVreg(0, inst.dest);
                }
                self.fpWebSyncAfterGpr(inst.dest);
            },
            .select => {
                if (inst.dest == 0) return;
                const dst: u8 = self.vregPhys(inst.dest) orelse 0;
                const true_v = inst.src2;
                const false_v = if (inst.arg_count > 0) inst.args[0] else 0;
                const cond_v = inst.src1;

                self.loadVregToReg(false_v, dst);
                const scratch: u8 = if (dst != 1) 1 else 2;
                self.loadVregToReg(true_v, scratch);

                if (self.vregPhys(cond_v)) |rc| {
                    self.emitRex(rc, rc);
                    self.emit8(0x85);
                    self.emitModRM(3, rc, rc);
                } else {
                    self.loadVregToReg(cond_v, 11);
                    self.emit8(0x4D);
                    self.emit8(0x85);
                    self.emit8(0xDB);
                }
                self.emitRex(dst, scratch);
                self.emit8(0x0F);
                self.emit8(0x45);
                self.emitModRM(3, dst, scratch);

                if (self.vregPhys(inst.dest) == null) {
                    self.storeRegToVreg(dst, inst.dest);
                }
            },
            .load_local => {
                self.loadSlotToReg(0, inst.slot);
                self.storeRegToVreg(0, inst.dest);
            },
            .store_local => {
                self.loadVregToReg(inst.src1, 0);
                self.storeRegToSlot(0, inst.slot);
            },
            .addr_of, .alloca => {
                if (self.vregPhys(inst.dest)) |rd| {
                    self.leaSlotToReg(rd, inst.slot);
                } else {
                    self.leaSlotToReg(0, inst.slot);
                    self.storeRegToVreg(0, inst.dest);
                }
            },
            .deref_load => {
                if (!self.emitFoldedMemAccess(inst, false)) {
                    const ptr_reg: u8 = self.vregPhys(inst.src1) orelse blk: {
                        self.loadVregToReg(inst.src1, 0);
                        break :blk 0;
                    };
                    if (!inst.unchecked_access) self.emitPtrTrapN(ptr_reg, 8);
                    const dst_reg: u8 = self.vregPhys(inst.dest) orelse 0;
                    self.emitMemLoadDisp(dst_reg, ptr_reg, 0);
                    if (self.vregPhys(inst.dest) == null) self.storeRegToVreg(dst_reg, inst.dest);
                }
            },
            .deref_store => {
                if (!self.emitFoldedMemAccess(inst, true)) {
                    const ptr_reg: u8 = self.vregPhys(inst.src1) orelse blk: {
                        self.loadVregToReg(inst.src1, 0);
                        break :blk 0;
                    };
                    if (!inst.unchecked_access) self.emitPtrTrapN(ptr_reg, 8);
                    // A cached f64 whose last use is this store can go straight
                    // from its SSE register to memory: one movq-to-memory instead
                    // of the GPR round trip. The publish skipped the home
                    // write-through for exactly these vregs, so the home is not
                    // current — but it is never read again, so that is fine. If
                    // the register was evicted in between, fpCacheWriteBack wrote
                    // the home and the GPR fallback below reads a current value.
                    const sv = inst.src2;
                    if (sv > 0 and sv < MAX_VREGS and self.fp_store_last_use[sv] and
                        self.fp_xmm[sv] != NO_XMM)
                    {
                        self.emitMemStoreXmmDisp(self.fp_xmm[sv], ptr_reg, 0);
                        // The mapping is deliberately kept: the same value may
                        // be stored again (e.g. one f64 written to two arrays),
                        // and dropping it here would leave the second store's
                        // GPR fallback reading a home that fpPublish never
                        // wrote. Eviction or the block boundary writes the
                        // home back first (fpCacheWriteBack).
                    } else {
                        // Route through loadVregToReg so an elided const is
                        // re-materialised and a stale GPR (e.g. clobbered by a
                        // call whose FP-cache drop did not invalidate the
                        // mapping) is reloaded from the spill slot.
                        const val_reg: u8 = blk: {
                            if (self.vregPhys(inst.src2)) |r| {
                                if (!self.vreg_elided_const[inst.src2]) break :blk r;
                                // Elided const in a GPR: the register may be
                                // stale after a call clobber. Reload from the
                                // spill slot via loadVregToReg.
                                const scratch: u8 = self.pickScratchReg(@as(u16, 1) << @intCast(ptr_reg));
                                self.loadVregToReg(inst.src2, scratch);
                                break :blk scratch;
                            }
                            const r: u8 = self.pickScratchReg(@as(u16, 1) << @intCast(ptr_reg));
                            self.loadVregToReg(inst.src2, r);
                            break :blk r;
                        };
                        self.emitMemStoreDisp(ptr_reg, val_reg, 0);
                    }
                }
            },
            .field_access => {
                const ptr_reg: u8 = self.vregPhys(inst.src1) orelse blk: {
                    self.loadVregToReg(inst.src1, 0);
                    break :blk 0;
                };
                if (!inst.unchecked_access) {
                    if (inst.field_offset == 0) {
                        self.emitPtrTrapN(ptr_reg, 8);
                    } else {
                        self.emitLeaRegDisp(11, ptr_reg, @intCast(inst.field_offset));
                        self.emitPtrTrapN(11, 8);
                    }
                }
                const dst_reg: u8 = self.vregPhys(inst.dest) orelse 0;
                self.emitMemLoadDisp(dst_reg, ptr_reg, @intCast(inst.field_offset));
                if (self.vregPhys(inst.dest) == null) self.storeRegToVreg(dst_reg, inst.dest);
            },
            .field_store => {
                const ptr_reg: u8 = self.vregPhys(inst.src1) orelse blk: {
                    self.loadVregToReg(inst.src1, 0);
                    break :blk 0;
                };
                if (!inst.unchecked_access) {
                    if (inst.field_offset == 0) {
                        self.emitPtrTrapN(ptr_reg, 8);
                    } else {
                        self.emitLeaRegDisp(11, ptr_reg, @intCast(inst.field_offset));
                        self.emitPtrTrapN(11, 8);
                    }
                }
                // Direct SSE-register store for a cached f64 whose last use is
                // this field store in its definition block (see deref_store).
                const sv = inst.src2;
                if (sv > 0 and sv < MAX_VREGS and self.fp_store_last_use[sv] and
                    self.fp_xmm[sv] != NO_XMM)
                {
                    self.emitMemStoreXmmDisp(self.fp_xmm[sv], ptr_reg, @intCast(inst.field_offset));
                    // Keep the mapping (see deref_store): a repeated store of
                    // the same value must still find the SSE register.
                } else {
                    const val_reg: u8 = self.vregPhys(inst.src2) orelse blk: {
                        const r: u8 = self.pickScratchReg(@as(u16, 1) << @intCast(ptr_reg));
                        self.loadVregToReg(inst.src2, r);
                        break :blk r;
                    };
                    self.emitMemStoreDisp(ptr_reg, val_reg, @intCast(inst.field_offset));
                }
            },

            // ── Arithmetic & Bitwise ──
            .add, .sub, .mul, .bit_and, .bit_or, .bit_xor => {
                self.compileRegBinOp(inst);
            },
            .div, .mod => {
                const known_c = inst.src2 > 0 and inst.src2 < MAX_VREGS and self.vreg_const_known[inst.src2];
                const known_imm: i64 = if (known_c) self.vreg_const_imm[inst.src2] else 0;
                if (known_c and (known_imm == 1 or known_imm == -1)) {
                    const dst_reg: u8 = self.vregPhys(inst.dest) orelse 0;
                    if (known_imm == -1) {
                        self.loadVregToReg(inst.src1, 0);
                        // Signed i64 division and remainder trap for INT64_MIN / -1.
                        // Keep that language-visible trap even though the result
                        // can otherwise be expressed as a copy/negate/zero.
                        self.mov64imm(1, @bitCast(@as(i64, std.math.minInt(i64))));
                        self.cur_rcx_const = null;
                        self.cur_r11_const = null;
                        self.emitBytes(&[_]u8{ 0x48, 0x39, 0xC8 }); // cmp rax, rcx
                        self.emitBytes(&[_]u8{ 0x75, 0x02 }); // jne past ud2
                        self.emitBytes(&[_]u8{ 0x0F, 0x0B }); // ud2
                        if (inst.op == .div) {
                            self.emitBytes(&[_]u8{ 0x48, 0xF7, 0xD8 }); // neg rax
                        } else {
                            self.emitBytes(&[_]u8{ 0x31, 0xC0 }); // xor eax, eax
                        }
                    } else if (inst.op == .div) {
                        self.loadVregToReg(inst.src1, 0);
                    } else {
                        self.emitBytes(&[_]u8{ 0x31, 0xC0 }); // x % 1 = 0
                    }
                    self.movRegReg(dst_reg, 0);
                    if (self.vregPhys(inst.dest) == null) self.storeRegToVreg(dst_reg, inst.dest);
                    return;
                }
                const known_u: u64 = if (known_imm > 0)
                    @intCast(known_imm)
                else if (known_imm < -1 and known_imm != std.math.minInt(i64))
                    @intCast(-known_imm)
                else
                    0;
                if (known_c and known_u > 1 and (known_u & (known_u - 1)) == 0) {
                    const sh: u6 = @intCast(@ctz(known_u));
                    const dst_reg: u8 = self.vregPhys(inst.dest) orelse 0;
                    self.loadVregToReg(inst.src1, 0);
                    if (inst.op == .mod) self.movRegReg(11, 0);
                    self.emit8(0x48);
                    self.emit8(0x99); // cqo (rdx = sign mask)
                    if (sh <= 63) {
                        const rshift: u8 = @intCast(64 - @as(u8, sh));
                        self.emit8(0x48);
                        self.emit8(0xC1);
                        self.emit8(0xEA);
                        self.emit8(rshift); // shr rdx, 64-sh
                    }
                    self.emit8(0x48);
                    self.emit8(0x01);
                    self.emit8(0xD0); // add rax, rdx
                    self.emit8(0x48);
                    self.emit8(0xC1);
                    self.emit8(0xF8);
                    self.emit8(sh); // sar rax, sh
                    if (inst.op == .mod) {
                        self.emit8(0x48);
                        self.emit8(0xC1);
                        self.emit8(0xE0);
                        self.emit8(sh); // shl rax, sh
                        self.emit8(0x49);
                        self.emit8(0x29);
                        self.emit8(0xC3); // sub r11, rax
                        self.movRegReg(dst_reg, 11);
                    } else {
                        if (known_imm < 0) self.emitBytes(&[_]u8{ 0x48, 0xF7, 0xD8 }); // negate quotient
                        self.movRegReg(dst_reg, 0);
                    }
                    if (self.vregPhys(inst.dest) == null) self.storeRegToVreg(dst_reg, inst.dest);
                    return;
                }
                if (known_c and known_u > 1) {
                    const magic_divisor: i64 = @intCast(known_u);
                    const magic = signedDivMagic(magic_divisor);
                    const dst_phys = self.vregPhys(inst.dest);
                    const s1_phys = self.vregPhys(inst.src1);
                    // r10 is owned by the register allocator (CALLER_SAVED_POOL
                    // contains r10), so it may hold a live vreg here. Only
                    // rax/rcx/rdx/rsp/rbp/r11 are reserved scratch: use r11.
                    const save_reg: u8 = if (s1_phys) |sp| sp else 11;
                    if (s1_phys == null) {
                        self.loadVregToReg(inst.src1, 11);
                        self.movRegReg(0, 11);
                    } else {
                        self.loadVregToReg(inst.src1, 0); // mov rax, s1_phys
                    }
                    // NOTE: the multiplier must never be cached in rcx/r11 across
                    // instructions. rcx is rdx:rax's implicit divisor register for
                    // `div`, and the general div/mod path below loads its divisor
                    // into rcx; a cached "rcx holds the magic" assumption then
                    // silently multiplies by the runtime divisor on the next
                    // iteration (wrong `-O2` answers). Load it fresh each time.
                    // A multiplier parked in a callee-saved register by
                    // analyzeParkedMagic is reused as-is: materialising it into
                    // rcx again would put the `movabs` back inside the loop.
                    // A parked register is only usable when the post-shift
                    // still lands in rdx: the doubled-multiplier form below
                    // relies on that too.
                    var mul_reg: u8 = 1;
                    for (self.cur_magic_vals[0..self.cur_magic_count], 0..) |mv, k| {
                        if (mv == magic.multiplier and self.cur_magic_shifts[k] == magic.shift) {
                            mul_reg = self.cur_extra_callee[k];
                            break;
                        }
                    }
                    if (mul_reg == 1) {
                        self.mov64imm(1, @bitCast(magic.multiplier));
                    }
                    self.cur_rcx_const = null;
                    self.cur_r11_const = null;
                    self.emitRex(4, mul_reg); // REX.W (+REX.B for r13-r15)
                    self.emit8(0xF7);
                    self.emitModRM(3, 5, mul_reg); // imul mul_reg -> rdx:rax
                    if (magic.multiplier < 0) {
                        self.emitRex(save_reg, 2);
                        self.emit8(0x01);
                        self.emitModRM(3, save_reg, 2); // add rdx, save_reg
                    }
                    self.movRegReg(0, 2);
                    self.emit8(0x48);
                    self.emit8(0xC1);
                    self.emit8(0xE8);
                    self.emit8(63); // shr rax, 63: extract sign bit in parallel with sar
                    if (magic.shift > 0) {
                        self.emit8(0x48);
                        self.emit8(0xC1);
                        self.emit8(0xFA);
                        self.emit8(magic.shift); // sar rdx, shift
                    }
                    self.emit8(0x48);
                    self.emit8(0x01);
                    self.emit8(0xC2); // add rdx, rax
                    if (inst.op == .mod) {
                        if (fitsI32NonMin(magic_divisor)) {
                            self.emitRex(0, 2);
                            self.emit8(0x69);
                            self.emitModRM(3, 0, 2);
                            self.emit32(@bitCast(@as(i32, @intCast(magic_divisor))));
                        } else {
                            self.movRegReg(0, 2);
                            self.mov64imm(1, @bitCast(magic_divisor));
                            self.cur_rcx_const = null;
                            self.cur_r11_const = null;
                            self.emit8(0x48);
                            self.emit8(0x0F);
                            self.emit8(0xAF);
                            self.emit8(0xC1); // imul rax, rcx
                        }
                        const dst_reg = dst_phys orelse 11;
                        if (dst_reg != save_reg) {
                            self.movRegReg(dst_reg, save_reg);
                        }
                        self.emitRex(0, dst_reg);
                        self.emit8(0x29);
                        self.emitModRM(3, 0, dst_reg); // sub dst_reg, rax
                        if (dst_phys == null) self.storeRegToVreg(dst_reg, inst.dest);
                    } else {
                        const dst_reg = dst_phys orelse 2;
                        self.movRegReg(dst_reg, 2);
                        if (known_imm < 0) {
                            self.emitRex(0, dst_reg);
                            self.emit8(0xF7);
                            self.emitModRM(3, 3, dst_reg); // neg dst_reg
                        }
                        if (dst_phys == null) self.storeRegToVreg(dst_reg, inst.dest);
                    }
                    return;
                }
                self.loadVregToReg(inst.src1, 0);
                self.loadVregToReg(inst.src2, 1);
                self.cur_rcx_const = null;
                self.cur_r11_const = null;
                self.emitTestRegZeroTrap(1);
                // Fast 32-bit division/mod when operands fit in non-negative 32-bit range
                self.movRegReg(2, 0);
                self.emit8(0x48);
                self.emit8(0x09);
                self.emit8(0xCA); // or rdx, rcx
                self.emit8(0x48);
                self.emit8(0xC1);
                self.emit8(0xEA);
                self.emit8(32); // shr rdx, 32
                const j_div64 = self.emitJccReloc(0x5, .code_offset, 0, fi); // jne div64
                self.emit8(0x31);
                self.emit8(0xD2); // xor edx, edx
                self.emit8(0xF7);
                self.emit8(0xF1); // div ecx (fast 32-bit div: ~10 cycles)
                const res_reg: u8 = if (inst.op == .mod) 2 else 0;
                self.storeRegToVreg(res_reg, inst.dest);
                if (self.deferred_div64_count < self.deferred_div64.len) {
                    self.deferred_div64[self.deferred_div64_count] = .{
                        .j_div64 = j_div64,
                        .resume_pos = self.code_len,
                        .res_reg = res_reg,
                        .dest = inst.dest,
                        .known_c = known_c,
                        .known_imm = known_imm,
                    };
                    self.deferred_div64_count += 1;
                }
            },
            .udiv, .umod => {
                const known_c = inst.src2 > 0 and inst.src2 < MAX_VREGS and self.vreg_const_known[inst.src2];
                const known_imm: i64 = if (known_c) self.vreg_const_imm[inst.src2] else 0;
                const known_u: u64 = @bitCast(known_imm);
                if (known_c and known_u > 1 and (known_u & (known_u - 1)) == 0) {
                    const dst_reg: u8 = self.vregPhys(inst.dest) orelse 0;
                    self.loadVregToReg(inst.src1, dst_reg);
                    if (inst.op == .udiv) {
                        const sh: u6 = @intCast(@ctz(known_u));
                        self.emit8(if (dst_reg >= 8) 0x49 else 0x48);
                        self.emit8(0xC1);
                        self.emit8(0xE8 | (dst_reg & 7)); // shr dst_reg, imm8
                        self.emit8(sh);
                    } else {
                        const mask = known_u - 1;
                        if (mask <= 0x7FFF_FFFF) {
                            self.emitAluRegImm32(4, dst_reg, @intCast(mask)); // and dst_reg, imm32
                        } else {
                            self.mov64imm(11, mask);
                            self.emitRex(11, dst_reg);
                            self.emit8(0x21);
                            self.emitModRM(3, 11, dst_reg); // and dst_reg, r11
                        }
                    }
                    if (self.vregPhys(inst.dest) == null) self.storeRegToVreg(dst_reg, inst.dest);
                    return;
                }
                self.loadVregToReg(inst.src1, 0);
                self.loadVregToReg(inst.src2, 1);
                self.cur_rcx_const = null;
                if (!(known_c and known_u != 0)) {
                    self.emitTestRegZeroTrap(1);
                }
                self.xorReg(2, 2); // xor edx, edx
                self.emit8(0x48);
                self.emit8(0xF7);
                self.emit8(0xF1); // div rcx
                const res_reg: u8 = if (inst.op == .umod) 2 else 0;
                self.storeRegToVreg(res_reg, inst.dest);
            },
            .shl, .shr, .ushr => {
                if (inst.src2 > 0 and inst.src2 < MAX_VREGS and self.vreg_const_known[inst.src2]) {
                    const sh = self.vreg_const_imm[inst.src2];
                    if (sh < 0 or sh >= 64) {
                        self.emit8(0x0F);
                        self.emit8(0x0B); // ud2 on invalid constant shift amount
                        if (inst.dest != 0) {
                            self.xorReg(0, 0);
                            self.storeRegToVreg(0, inst.dest);
                        }
                        return;
                    }
                    const dst_reg: u8 = self.vregPhys(inst.dest) orelse 0;
                    self.loadVregToReg(inst.src1, dst_reg);
                    const subop: u8 = switch (inst.op) {
                        .shl => 4,
                        .shr => 7,
                        .ushr => 5,
                        else => 4,
                    };
                    self.emit8(if (dst_reg >= 8) 0x49 else 0x48);
                    self.emit8(0xC1);
                    self.emit8(0xC0 | (subop << 3) | (dst_reg & 7));
                    self.emit8(@intCast(@as(u6, @intCast(sh))));
                    if (self.vregPhys(inst.dest) == null) self.storeRegToVreg(dst_reg, inst.dest);
                    return;
                }
                const dst_reg: u8 = self.vregPhys(inst.dest) orelse 0;
                self.loadVregToReg(inst.src1, dst_reg);
                self.loadVregToReg(inst.src2, 1);
                self.cur_rcx_const = null;
                self.emitCmpRegImm32(1, 64);
                self.emit8(0x72);
                self.emit8(0x02); // jb +2 (unsigned < 64)
                self.emit8(0x0F);
                self.emit8(0x0B); // ud2 (trap on < 0 or >= 64 shift)
                self.emit8(if (dst_reg >= 8) 0x49 else 0x48);
                self.emit8(0xD3);
                const subop: u8 = switch (inst.op) {
                    .shl => 4,
                    .shr => 7,
                    .ushr => 5,
                    else => 4,
                };
                self.emit8(0xC0 | (subop << 3) | (dst_reg & 7));
                if (self.vregPhys(inst.dest) == null) self.storeRegToVreg(dst_reg, inst.dest);
            },
            .sext8 => {
                self.loadVregToReg(inst.src1, 0);
                self.emit8(0x48);
                self.emit8(0x0F);
                self.emit8(0xBE);
                self.emit8(0xC0); // movsx rax, al
                self.storeRegToVreg(0, inst.dest);
            },
            .sext16 => {
                self.loadVregToReg(inst.src1, 0);
                self.emit8(0x48);
                self.emit8(0x0F);
                self.emit8(0xBF);
                self.emit8(0xC0); // movsx rax, ax
                self.storeRegToVreg(0, inst.dest);
            },
            .sext32 => {
                const dst_reg: u8 = self.vregPhys(inst.dest) orelse 0;
                self.loadVregToReg(inst.src1, dst_reg);
                self.emitRex(dst_reg, dst_reg);
                self.emit8(0x63);
                self.emitModRM(3, dst_reg, dst_reg); // movsxd dst_reg, dst_reg
                if (self.vregPhys(inst.dest) == null) self.storeRegToVreg(dst_reg, inst.dest);
            },
            .zext8 => {
                self.loadVregToReg(inst.src1, 0);
                self.emit8(0x48);
                self.emit8(0x0F);
                self.emit8(0xB6);
                self.emit8(0xC0); // movzx rax, al
                self.storeRegToVreg(0, inst.dest);
            },
            .zext16 => {
                self.loadVregToReg(inst.src1, 0);
                self.emit8(0x48);
                self.emit8(0x0F);
                self.emit8(0xB7);
                self.emit8(0xC0); // movzx rax, ax
                self.storeRegToVreg(0, inst.dest);
            },
            .zext32 => {
                const dst_reg: u8 = self.vregPhys(inst.dest) orelse 0;
                self.loadVregToReg(inst.src1, dst_reg);
                if (dst_reg >= 8) self.emit8(0x45); // REX.R & REX.B for r8..r15
                self.emit8(0x89);
                self.emitModRM(3, dst_reg & 7, dst_reg & 7); // mov dst32, dst32 (zero-extends to 64-bit)
                if (self.vregPhys(inst.dest) == null) self.storeRegToVreg(dst_reg, inst.dest);
            },

            // ── IEEE-754 Floating-Point (SSE2, f64 bits in 64-bit GPR vregs) ──
            .fadd, .fsub, .fmul, .fdiv => {
                // Preferred path: the whole op stays in SSE registers, so the
                // three movq the GPR sequence needs around one arithmetic
                // instruction disappear.
                if (self.fpEmitArith(inst)) return;
                self.fpHomeRepair(inst.src1);
                self.fpHomeRepair(inst.src2);
                const s1_reg: u8 = self.vregPhys(inst.src1) orelse blk: {
                    self.loadVregToReg(inst.src1, 0);
                    break :blk 0;
                };
                const s2_reg: u8 = self.vregPhys(inst.src2) orelse blk: {
                    self.loadVregToReg(inst.src2, 1);
                    break :blk 1;
                };
                const dst_reg: u8 = self.vregPhys(inst.dest) orelse 0;
                // movq xmm0, s1_reg; movq xmm1, s2_reg
                self.emit8(0x66);
                self.emit8(if (s1_reg >= 8) 0x49 else 0x48);
                self.emit8(0x0F);
                self.emit8(0x6E);
                self.emit8(0xC0 | (s1_reg & 7));
                self.emit8(0x66);
                self.emit8(if (s2_reg >= 8) 0x49 else 0x48);
                self.emit8(0x0F);
                self.emit8(0x6E);
                self.emit8(0xC8 | (s2_reg & 7));
                // F2 0F <op> C1
                self.emit8(0xF2);
                self.emit8(0x0F);
                self.emit8(switch (inst.op) {
                    .fadd => 0x58,
                    .fsub => 0x5C,
                    .fmul => 0x59,
                    .fdiv => 0x5E,
                    else => 0x58,
                });
                self.emit8(0xC1);
                // movq dst_reg, xmm0
                self.emit8(0x66);
                self.emit8(if (dst_reg >= 8) 0x49 else 0x48);
                self.emit8(0x0F);
                self.emit8(0x7E);
                self.emit8(0xC0 | (dst_reg & 7));
                if (self.vregPhys(inst.dest) == null) self.storeRegToVreg(dst_reg, inst.dest);
                self.fpWebSyncAfterGpr(inst.dest);
            },
            .fmadd => {
                const acc_vreg: u16 = @intCast(inst.imm);
                self.fpHomeRepair(inst.src1);
                self.fpHomeRepair(inst.src2);
                self.fpHomeRepair(acc_vreg);
                const s1_reg: u8 = self.vregPhys(inst.src1) orelse blk: {
                    self.loadVregToReg(inst.src1, 0);
                    break :blk 0;
                };
                const s2_reg: u8 = self.vregPhys(inst.src2) orelse blk: {
                    self.loadVregToReg(inst.src2, 1);
                    break :blk 1;
                };
                const acc_reg: u8 = self.vregPhys(acc_vreg) orelse blk: {
                    self.loadVregToReg(acc_vreg, 2);
                    break :blk 2;
                };
                const dst_reg: u8 = self.vregPhys(inst.dest) orelse 0;
                // movq xmm1, s1_reg; movq xmm2, s2_reg; movq xmm0, acc_reg
                self.emit8(0x66);
                self.emit8(if (s1_reg >= 8) 0x49 else 0x48);
                self.emit8(0x0F);
                self.emit8(0x6E);
                self.emit8(0xC8 | (s1_reg & 7));
                self.emit8(0x66);
                self.emit8(if (s2_reg >= 8) 0x49 else 0x48);
                self.emit8(0x0F);
                self.emit8(0x6E);
                self.emit8(0xD0 | (s2_reg & 7));
                self.emit8(0x66);
                self.emit8(if (acc_reg >= 8) 0x49 else 0x48);
                self.emit8(0x0F);
                self.emit8(0x6E);
                self.emit8(0xC0 | (acc_reg & 7));
                // vfmadd231sd xmm0, xmm1, xmm2 (C4 E2 F1 B9 C2)
                self.emit8(0xC4);
                self.emit8(0xE2);
                self.emit8(0xF1);
                self.emit8(0xB9);
                self.emit8(0xC2);
                // movq dst_reg, xmm0
                self.emit8(0x66);
                self.emit8(if (dst_reg >= 8) 0x49 else 0x48);
                self.emit8(0x0F);
                self.emit8(0x7E);
                self.emit8(0xC0 | (dst_reg & 7));
                if (self.vregPhys(inst.dest) == null) self.storeRegToVreg(dst_reg, inst.dest);
                self.fpWebSyncAfterGpr(inst.dest);
            },
            .fneg => {
                const dst_reg: u8 = self.vregPhys(inst.dest) orelse 0;
                self.loadVregToReg(inst.src1, dst_reg);
                self.emit8(if (dst_reg >= 8) 0x49 else 0x48);
                self.emit8(0x0F);
                self.emit8(0xBA);
                self.emit8(0xF8 | (dst_reg & 7)); // btc dst_reg, 63 (flip sign bit in 1 instruction)
                self.emit8(63);
                if (self.vregPhys(inst.dest) == null) self.storeRegToVreg(dst_reg, inst.dest);
            },
            .fcmp_eq, .fcmp_ne, .fcmp_lt, .fcmp_le, .fcmp_gt, .fcmp_ge => {
                // Preferred path: read both operands straight out of the
                // SSE registers when they are already there, and run ucomisd.
                if (!self.fpEmitCompare(inst)) {
                    // The GPR spelling reads both operands out of their homes,
                    // and a web member whose stores the loop has been skipping
                    // has a home that is behind the register.
                    self.fpHomeRepair(inst.src1);
                    self.fpHomeRepair(inst.src2);
                    self.emitUcomisdFromGprs(inst);
                }
                switch (inst.op) {
                    .fcmp_eq => {
                        self.emit8(0x0F);
                        self.emit8(0x94);
                        self.emit8(0xC0); // sete al
                        self.emit8(0x0F);
                        self.emit8(0x9B);
                        self.emit8(0xC1); // setnp cl
                        self.emit8(0x20);
                        self.emit8(0xC8); // and al, cl
                    },
                    .fcmp_ne => {
                        self.emit8(0x0F);
                        self.emit8(0x95);
                        self.emit8(0xC0); // setne al
                        self.emit8(0x0F);
                        self.emit8(0x9A);
                        self.emit8(0xC1); // setp cl
                        self.emit8(0x08);
                        self.emit8(0xC8); // or al, cl
                    },
                    .fcmp_gt, .fcmp_lt => {
                        self.emit8(0x0F);
                        self.emit8(0x97);
                        self.emit8(0xC0); // seta al
                    },
                    .fcmp_ge, .fcmp_le => {
                        self.emit8(0x0F);
                        self.emit8(0x93);
                        self.emit8(0xC0); // setae al
                    },
                    else => {},
                }
                const dst_reg: u8 = self.vregPhys(inst.dest) orelse 0;
                self.emitRex(dst_reg, 0);
                self.emit8(0x0F);
                self.emit8(0xB6);
                self.emitModRM(3, dst_reg, 0); // movzx dst_reg, al
                if (self.vregPhys(inst.dest) == null) self.storeRegToVreg(dst_reg, inst.dest);
            },
            .itof => {
                self.loadVregToReg(inst.src1, 0);
                var cached = false;
                if (self.fp_xmm_cache_on and inst.dest != 0 and inst.dest < MAX_VREGS and self.fp_vreg[inst.dest]) {
                    if (self.fpCacheAcquire(inst.dest, 0)) |xr| {
                        // cvtsi2sd writes only the low 64 bits of xr and leaves
                        // the upper half untouched, so the instruction keeps a
                        // false dependency on whatever wrote xr last. A loop that
                        // reuses xr for the converted value then serialises every
                        // iteration on the previous one's arithmetic. The zeroing
                        // idiom is resolved at rename with no latency and breaks
                        // that edge, so the conversion only waits for its integer
                        // source - which is what the GPR round-trip's full-width
                        // movq achieved, without the three extra moves.
                        self.emitRexSse(false, xr, xr);
                        self.emit8(0x0F);
                        self.emit8(0x57);
                        self.emitModRM(3, xr, xr); // xorps xr, xr
                        // cvtsi2sd xr, rax
                        self.emit8(0xF2);
                        self.emitRexSse(true, xr, 0);
                        self.emit8(0x0F);
                        self.emit8(0x2A);
                        self.emitModRM(3, xr, 0);
                        self.fpPublish(inst.dest, xr);
                        cached = true;
                    }
                }
                if (!cached) {
                    self.emit8(0xF2);
                    self.emit8(0x48);
                    self.emit8(0x0F);
                    self.emit8(0x2A);
                    self.emit8(0xC0);
                    self.emit8(0x66);
                    self.emit8(0x48);
                    self.emit8(0x0F);
                    self.emit8(0x7E);
                    self.emit8(0xC0);
                    self.storeRegToVreg(0, inst.dest);
                }
            },
            // Bit reinterpretation. In this backend an f64 value already *is*
            // its IEEE bits in a 64-bit vreg - the SSE cache only keeps recent
            // arithmetic results under that representation - so both directions
            // are a copy, not a `movq` between register files.
            //
            // Writing `movq rax, xmm(src)` here read whatever the register
            // happened to contain: `@f64_to_bits(1.0)` returned 0, 4, or 7
            // depending on what the allocator had left behind. The value is
            // already the answer; forcing it home is the whole operation.
            //
            // This still removes the allocation: the model code did
            // `@malloc(8)`/`store`/`@read_u64`/`@free` to do exactly this copy
            // through memory, once per bitcast.
            .f64_to_bits => {
                self.fpHomeRepair(inst.args[0]);
                self.loadVregToReg(inst.args[0], 0);
                self.storeRegToVreg(0, inst.dest);
            },
            .f64_from_bits => {
                self.loadVregToReg(inst.args[0], 0);
                var cached = false;
                if (self.fp_xmm_cache_on and inst.dest != 0 and inst.dest < MAX_VREGS and self.fp_vreg[inst.dest]) {
                    if (self.fpCacheAcquire(inst.dest, 0)) |xr| {
                        self.emit8(0x66);
                        self.emitRexSse(true, xr, 0);
                        self.emit8(0x0F);
                        self.emit8(0x6E);
                        self.emitModRM(3, xr, 0); // movq xmm(dst), rax
                        self.fpPublish(inst.dest, xr);
                        cached = true;
                    }
                }
                if (!cached) self.storeRegToVreg(0, inst.dest);
            },
            .uitof => {
                self.loadVregToReg(inst.src1, 0);
                // For values below 2^63 the signed conversion is already exact.
                // For the upper half, convert ((x >> 1) | (x & 1)) and double;
                // this preserves round-to-nearest-even for the full u64 range.
                self.emit8(0x48);
                self.emit8(0x85);
                self.emit8(0xC0); // test rax, rax
                const low_path = self.emitJccReloc(0x9, .code_offset, 0, fi); // jns
                self.emit8(0x48);
                self.emit8(0x89);
                self.emit8(0xC1); // mov rcx, rax
                self.emit8(0x48);
                self.emit8(0xD1);
                self.emit8(0xE9); // shr rcx, 1
                self.emit8(0x48);
                self.emit8(0x83);
                self.emit8(0xE0);
                self.emit8(0x01); // and rax, 1
                self.emit8(0x48);
                self.emit8(0x09);
                self.emit8(0xC1); // or rcx, rax
                self.emit8(0x66);
                self.emit8(0x48);
                self.emit8(0x0F);
                self.emit8(0x6E);
                self.emit8(0xC1); // movq xmm0, rcx
                self.emit8(0xF2);
                self.emit8(0x48);
                self.emit8(0x0F);
                self.emit8(0x2A);
                self.emit8(0xC1); // cvtsi2sd xmm0, rcx
                self.emit8(0xF2);
                self.emit8(0x0F);
                self.emit8(0x58);
                self.emit8(0xC0); // addsd xmm0, xmm0
                const done = self.emitJmpReloc(.code_offset, 0, fi);
                const low_offset = self.code_len;
                self.relocs[low_path].target_id = low_offset;
                self.loadVregToReg(inst.src1, 0);
                self.emit8(0xF2);
                self.emit8(0x48);
                self.emit8(0x0F);
                self.emit8(0x2A);
                self.emit8(0xC0); // cvtsi2sd xmm0, rax
                self.relocs[done].target_id = self.code_len;
                self.emit8(0x66);
                self.emit8(0x48);
                self.emit8(0x0F);
                self.emit8(0x7E);
                self.emit8(0xC0); // movq rax, xmm0
                self.storeRegToVreg(0, inst.dest);
            },
            .ftoi => {
                // Bring the f64 operand into an SSE register: from the cache when
                // it is already there, which is the whole point of treating ftoi
                // as a cached read, so the conversion reads the last arithmetic
                // result directly instead of forcing it home and back. When the
                // cache cannot serve it the home is loaded into xmm0, which is the
                // spelling this always used, so the fallback is unchanged.
                var xc: u8 = 0;
                var from_cache = false;
                if (self.fp_xmm_cache_on and inst.src1 != 0 and inst.src1 < MAX_VREGS) {
                    if (self.fpOperandXmm(inst.src1, 0, 0)) |r| {
                        xc = r;
                        from_cache = true;
                    }
                }
                if (!from_cache) {
                    self.loadVregToReg(inst.src1, 1); // rcx = raw f64 bits
                    // movq xmm0, rcx
                    self.emit8(0x66);
                    self.emit8(0x48);
                    self.emit8(0x0F);
                    self.emit8(0x6E);
                    self.emit8(0xC1);
                    xc = 0;
                }
                // cvttsd2si rax, xc — F2 REX.W 0F 2C /r (reg=rax, rm=xc)
                self.emit8(0xF2);
                self.emitRexSse(true, 0, xc);
                self.emit8(0x0F);
                self.emit8(0x2C);
                self.emitModRM(3, 0, xc);
                // Trap if cvttsd2si returned INT64_MIN (NaN/Inf/OOB) unless input == -2^63
                self.mov64imm(11, 0x8000_0000_0000_0000);
                self.emit8(0x4C);
                self.emit8(0x39);
                self.emit8(0xD8); // cmp rax, r11
                const ftoi_ok1 = self.emitJccReloc(0x5, .code_offset, 0, fi); // jne .ok
                // The cold path compares the input bit pattern; the cached spelling
                // has it only in SSE, so bring it to rcx here rather than on the
                // hot path. The home spelling already left it in rcx.
                if (from_cache) self.movqXmmToGpr(1, xc);
                self.mov64imm(11, 0xC3E0_0000_0000_0000);
                self.emit8(0x4C);
                self.emit8(0x39);
                self.emit8(0xD9); // cmp rcx, r11
                const ftoi_ok2 = self.emitJccReloc(0x4, .code_offset, 0, fi); // je .ok
                self.emit8(0x0F);
                self.emit8(0x0B); // ud2
                const ftoi_done = self.code_len;
                self.relocs[ftoi_ok1].target_id = ftoi_done;
                self.relocs[ftoi_ok2].target_id = ftoi_done;
                self.storeRegToVreg(0, inst.dest);
                // Release the operand at its last use, as the arithmetic and
                // compare paths do, so a dead f64 does not hold a register the
                // next iteration would otherwise have to evict and write back.
                if (from_cache and !self.vreg_const_known[inst.src1] and
                    self.vreg_last_use[inst.src1] == self.cur_inst_pos) self.fpCacheDropVreg(inst.src1);
            },
            .ftou => {
                self.loadVregToReg(inst.src1, 1); // rcx = raw f64 bits
                self.emit8(0x66);
                self.emit8(0x48);
                self.emit8(0x0F);
                self.emit8(0x6E);
                self.emit8(0xC1); // movq xmm0, rcx
                self.emit8(0x0F);
                self.emit8(0x57);
                self.emit8(0xC9); // xorps xmm1, xmm1
                self.emit8(0x66);
                self.emit8(0x0F);
                self.emit8(0x2E);
                self.emit8(0xC1); // ucomisd xmm0, xmm1
                const bad_negative = self.emitJccReloc(0x2, .code_offset, 0, fi); // jb also catches unordered NaN

                self.mov64imm(11, 0x43F0_0000_0000_0000); // 2^64
                self.emit8(0x66);
                self.emit8(0x49);
                self.emit8(0x0F);
                self.emit8(0x6E);
                self.emit8(0xCB); // movq xmm1, r11
                self.emit8(0x66);
                self.emit8(0x0F);
                self.emit8(0x2E);
                self.emit8(0xC1); // ucomisd xmm0, xmm1
                const bad_too_large = self.emitJccReloc(0x3, .code_offset, 0, fi); // jae

                self.mov64imm(11, 0x43E0_0000_0000_0000); // 2^63
                self.emit8(0x66);
                self.emit8(0x49);
                self.emit8(0x0F);
                self.emit8(0x6E);
                self.emit8(0xCB); // movq xmm1, r11
                self.emit8(0x66);
                self.emit8(0x0F);
                self.emit8(0x2E);
                self.emit8(0xC1); // ucomisd xmm0, xmm1
                const high_path = self.emitJccReloc(0x3, .code_offset, 0, fi); // jae

                self.emit8(0xF2);
                self.emit8(0x48);
                self.emit8(0x0F);
                self.emit8(0x2C);
                self.emit8(0xC0); // cvttsd2si rax, xmm0
                const low_done = self.emitJmpReloc(.code_offset, 0, fi);

                const high_offset = self.code_len;
                self.relocs[high_path].target_id = high_offset;
                self.mov64imm(11, 0x3FE0_0000_0000_0000); // 0.5
                self.emit8(0x66);
                self.emit8(0x49);
                self.emit8(0x0F);
                self.emit8(0x6E);
                self.emit8(0xCB); // movq xmm1, r11
                self.emit8(0xF2);
                self.emit8(0x0F);
                self.emit8(0x59);
                self.emit8(0xC1); // mulsd xmm0, xmm1
                self.emit8(0xF2);
                self.emit8(0x48);
                self.emit8(0x0F);
                self.emit8(0x2C);
                self.emit8(0xC0); // cvttsd2si rax, xmm0 (now below 2^63)
                self.emit8(0x48);
                self.emit8(0xD1);
                self.emit8(0xE0); // shl rax, 1
                const high_done = self.emitJmpReloc(.code_offset, 0, fi);

                const trap_offset = self.code_len;
                self.relocs[bad_negative].target_id = trap_offset;
                self.relocs[bad_too_large].target_id = trap_offset;
                self.emit8(0x0F);
                self.emit8(0x0B); // ud2
                const done_offset = self.code_len;
                self.relocs[low_done].target_id = done_offset;
                self.relocs[high_done].target_id = done_offset;
                self.storeRegToVreg(0, inst.dest);
            },
            .f32_to_f64 => {
                // Canonical slots already store IEEE-754 f64 bits
                self.loadVregToReg(inst.src1, 0);
                self.storeRegToVreg(0, inst.dest);
            },
            .f64_to_f32 => {
                // Round via single precision and widen back so slot stays canonical f64
                self.loadVregToReg(inst.src1, 0);
                self.emit8(0x66);
                self.emit8(0x48);
                self.emit8(0x0F);
                self.emit8(0x6E);
                self.emit8(0xC0); // movq xmm0, rax
                self.emit8(0xF2);
                self.emit8(0x0F);
                self.emit8(0x5A);
                self.emit8(0xC0); // cvtsd2ss xmm0, xmm0
                self.emit8(0xF3);
                self.emit8(0x0F);
                self.emit8(0x5A);
                self.emit8(0xC0); // cvtss2sd xmm0, xmm0
                self.emit8(0x66);
                self.emit8(0x48);
                self.emit8(0x0F);
                self.emit8(0x7E);
                self.emit8(0xC0); // movq rax, xmm0
                self.storeRegToVreg(0, inst.dest);
            },
            .cmp_eq, .cmp_ne, .cmp_lt, .cmp_le, .cmp_gt, .cmp_ge, .ucmp_lt, .ucmp_le, .ucmp_gt, .ucmp_ge => {
                const eff_op = self.emitCmpOperands(inst.op, inst.src1, inst.src2);
                self.emit8(0x0F);
                self.emit8(0x90 | cmpCc(eff_op));
                self.emit8(0xC0);
                self.emit8(0x48);
                self.emit8(0x0F);
                self.emit8(0xB6);
                self.emit8(0xC0);
                self.storeRegToVreg(0, inst.dest);
            },

            // ── Unary ──
            .neg => {
                if (self.vregPhys(inst.dest)) |rd| {
                    self.loadVregToReg(inst.src1, rd);
                    self.emit8(if (rd >= 8) 0x49 else 0x48);
                    self.emit8(0xF7);
                    self.emit8(0xD8 | (rd & 7));
                } else {
                    self.loadVregToReg(inst.src1, 0);
                    self.emit8(0x48);
                    self.emit8(0xF7);
                    self.emit8(0xD8);
                    self.storeRegToVreg(0, inst.dest);
                }
            },
            .bit_not => {
                if (self.vregPhys(inst.dest)) |rd| {
                    self.loadVregToReg(inst.src1, rd);
                    self.emit8(if (rd >= 8) 0x49 else 0x48);
                    self.emit8(0xF7);
                    self.emit8(0xD0 | (rd & 7));
                } else {
                    self.loadVregToReg(inst.src1, 0);
                    self.emit8(0x48);
                    self.emit8(0xF7);
                    self.emit8(0xD0);
                    self.storeRegToVreg(0, inst.dest);
                }
            },
            .logic_not => {
                self.loadVregToReg(inst.src1, 0);
                self.emit8(0x48);
                self.emit8(0x85);
                self.emit8(0xC0);
                self.emit8(0x0F);
                self.emit8(0x94);
                self.emit8(0xC0);
                self.emit8(0x48);
                self.emit8(0x0F);
                self.emit8(0xB6);
                self.emit8(0xC0);
                self.storeRegToVreg(0, inst.dest);
            },

            // ── Control flow ──
            .unreachable_trap => {
                self.emit8(0x0F);
                self.emit8(0x0B);
            },

            // Branchless fixed-array bounds check: `idx` and `len` are both
            // vregs, so the compare is assembled here rather than going
            // through `compileRegBinOp` (which would materialise the boolean
            // result, and the result is not a value anybody reads).
            //
            //   cmp idx, len
            //   jb  .ok          <- one forward, always-taken branch
            //   ud2              <- the whole trap path, one byte pair
            // .ok:
            //
            // Straight-line: no block edge is created, so the loop body the
            // check sits in is not split and no live value is spilled. That is
            // the entire point of the op: the equivalent `cond_jump ? ok :
            // trap` shape cost 5.7x on the pretrain barometer.
            .bounds_check => {
                // `emitCmpOperands` leaves the flags set for `cmp idx, len` and
                // folds a constant length into `cmp reg, imm` for free, which
                // is the common case: the length of a `[N]T` is a compile-time
                // constant.
                //
                // The branch is `jae .trap`, i.e. NOT taken on every valid
                // access, and the trap is parked out of line. Emitting the
                // trap inline behind a taken `jb .ok` instead measured 15 563
                // ms/step against a 13 027 ms/step baseline on the pretrain
                // barometer: a taken branch per element is what costs, not the
                // compare.
                //
                // `emitCmpOperands` may swap the operands (constant idx on
                // the left, non-constant len on the right), returning
                // `.ucmp_gt` for the flipped compare `cmp len, idx`. The
                // flags then describe the swapped relation, so the trap
                // condition flips with it: trap when NOT(len > idx), i.e.
                // `jbe .trap`. Ignoring the returned op here trapped on
                // every *valid* access of that shape (const index into a
                // runtime-length container).
                const eff_op = self.emitCmpOperands(.ucmp_lt, inst.src1, inst.src2);
                const trap_cc: u8 = if (eff_op == .ucmp_gt) 0x6 else 0x3; // jbe / jae
                const j_trap = self.emitJccReloc(trap_cc, .code_offset, 0, fi);
                if (self.deferred_bounds_count < self.deferred_bounds.len) {
                    self.deferred_bounds[self.deferred_bounds_count] = .{ .j_trap = j_trap };
                    self.deferred_bounds_count += 1;
                } else {
                    // Table full: emit the trap inline rather than dropping it.
                    self.relocs[j_trap].target_id = self.code_len;
                    self.emit8(0x0F);
                    self.emit8(0x0B);
                }
            },
            .jump => {
                self.fpEmitPinLoadsForTarget(cur_bi, inst.target_block);
                if (inst.target_block != self.cur_next_emit_bi) {
                    _ = self.emitJmpReloc(.block, inst.target_block, fi);
                }
            },
            .cond_jump => {
                self.fpEmitPinLoadsForBranch(cur_bi, inst);
                if (self.vregPhys(inst.src1)) |rs| {
                    self.emitRex(rs, rs);
                    self.emit8(0x85);
                    self.emitModRM(3, rs, rs);
                } else {
                    self.loadVregToReg(inst.src1, 0);
                    self.emit8(0x48);
                    self.emit8(0x85);
                    self.emit8(0xC0);
                }
                if (self.cur_shrink_shared and cur_bi == 0) {
                    const cont_bi = self.cur_shrink_cont_bi;
                    if (inst.target_block == cont_bi) {
                        _ = self.emitJccReloc(0x5, .block, cont_bi, fi);
                    } else {
                        _ = self.emitJccReloc(0x4, .block, cont_bi, fi);
                    }
                    if (self.cur_shrink_ret_is_imm) {
                        self.mov64imm(0, @bitCast(self.cur_shrink_ret_imm));
                    } else if (self.cur_shrink_ret_vreg != 0) {
                        const ir_fn = &self.ir.fns[fi];
                        for (0..ir_fn.param_count) |pi| {
                            if (self.param_target_vreg[pi] == self.cur_shrink_ret_vreg) {
                                const r = ARG_REGS[pi];
                                if (r != 0) self.movRegReg(0, r);
                                break;
                            }
                        }
                    }
                    self.emit8(0xC3);
                    return;
                }
                if (inst.target_block == self.cur_next_emit_bi) {
                    _ = self.emitJccReloc(0x4, .block, inst.alt_block, fi);
                } else if (inst.alt_block == self.cur_next_emit_bi) {
                    _ = self.emitJccReloc(0x5, .block, inst.target_block, fi);
                } else {
                    _ = self.emitJccReloc(0x5, .block, inst.target_block, fi);
                    _ = self.emitJmpReloc(.block, inst.alt_block, fi);
                }
            },
            .ret => {
                if (inst.src1 != 0) {
                    self.loadVregToReg(inst.src1, 0);
                } else {
                    self.xorReg(0, 0);
                }
                self.emitEpilogueReturn();
            },

            // ── Calls (supporting up to 8 System V ABI params) ──
            .call => {
                self.cur_rcx_const = null;
                const callee_fi = self.resolveCallTarget(inst) orelse {
                    self.invalid_reference = true;
                    return;
                };
                const stack_args: usize = if (inst.arg_count > 6) inst.arg_count - 6 else 0;
                const stack_pad: u32 = if (stack_args % 2 == 1) 8 else 0;
                self.subRspImm(stack_pad);
                if (stack_args > 0) {
                    var si: usize = inst.arg_count;
                    while (si > 6) {
                        si -= 1;
                        self.loadVregToReg(inst.args[si], 0);
                        self.pushReg(0);
                    }
                }
                self.emitRegArgsLoad(&inst.args, @min(inst.arg_count, 6));
                self.emitCallReloc(.fn_call, callee_fi);
                self.addRspImm(@as(u32, @intCast(stack_args)) * 8 + stack_pad);
                if (inst.dest != 0) self.storeRegToVreg(0, inst.dest);
            },
            .call_indirect => {
                self.cur_rcx_const = null;
                // Target fn pointer in inst.src1; save in r11 and verify exact .fn_addr CFI entry before arg loads
                self.loadVregToReg(inst.src1, 11);
                self.emitCallReloc(.chk_cfi_fn, 0);
                const stack_args: usize = if (inst.arg_count > 6) inst.arg_count - 6 else 0;
                const stack_pad: u32 = if (stack_args % 2 == 1) 8 else 0;
                self.subRspImm(stack_pad);
                if (stack_args > 0) {
                    var si: usize = inst.arg_count;
                    while (si > 6) {
                        si -= 1;
                        self.loadVregToReg(inst.args[si], 0);
                        self.pushReg(0);
                    }
                }
                self.emitRegArgsLoad(&inst.args, @min(inst.arg_count, 6));
                self.emit8(0x41);
                self.emit8(0xFF);
                self.emit8(0xD3); // call r11
                self.addRspImm(@as(u32, @intCast(stack_args)) * 8 + stack_pad);
                if (inst.dest != 0) self.storeRegToVreg(0, inst.dest);
            },

            // ── Builtins ──
            .call_print, .call_println => {
                self.loadVregToReg(inst.args[0], 6);
                self.emitPtrTrap(6);
                self.emit8(0x48);
                self.emit8(0x8B);
                self.emit8(0x56);
                self.emit8(0xF8);
                self.mov64imm(0, 1);
                self.mov64imm(7, 1);
                self.syscallInst();
                if (inst.op == .call_println) {
                    const nl_idx = self.addString("\n");
                    self.leaRipRodata(6, nl_idx);
                    self.mov64imm(0, 1);
                    self.mov64imm(7, 1);
                    self.mov64imm(2, 1);
                    self.syscallInst();
                }
                if (inst.dest != 0) {
                    self.xorReg(0, 0);
                    self.storeRegToVreg(0, inst.dest);
                }
            },
            .call_panic => {
                self.loadVregToReg(inst.args[0], 6);
                self.emit8(0x48);
                self.emit8(0x85);
                self.emit8(0xF6); // test rsi, rsi
                const skip_msg = self.emitJccReloc(0x4, .code_offset, 0, fi);
                self.emit8(0x48);
                self.emit8(0x8B);
                self.emit8(0x56);
                self.emit8(0xF8); // mov rdx, [rsi - 8]
                self.mov64imm(0, 1);
                self.mov64imm(7, 2); // stderr
                self.syscallInst();
                self.relocs[skip_msg].target_id = self.code_len;
                const nl_idx = self.addString("\n");
                self.leaRipRodata(6, nl_idx);
                self.mov64imm(0, 1);
                self.mov64imm(7, 2);
                self.mov64imm(2, 1);
                self.syscallInst();
                self.mov64imm(7, 1);
                self.mov64imm(0, 60);
                self.syscallInst();
            },
            .call_print_int, .call_printptr => {
                self.loadVregToReg(inst.args[0], 7);
                self.emitCallReloc(.printint, 0);
                if (inst.dest != 0) {
                    self.xorReg(0, 0);
                    self.storeRegToVreg(0, inst.dest);
                }
            },
            .call_exit => {
                self.loadVregToReg(inst.args[0], 7);
                self.mov64imm(0, 60);
                self.syscallInst();
            },
            .call_sizeof => {
                if (inst.dest != 0) {
                    self.mov64imm(0, 8);
                    self.storeRegToVreg(0, inst.dest);
                }
            },
            .call_syscall => {
                const sc_regs = [_]u8{ 0, 7, 6, 2, 10, 8, 9 };
                var ai: i32 = @intCast(@min(inst.arg_count, sc_regs.len));
                while (ai > 0) {
                    ai -= 1;
                    self.loadVregToReg(inst.args[@intCast(ai)], 0);
                    self.pushReg(0);
                }
                for (0..@min(inst.arg_count, sc_regs.len)) |ri| {
                    self.popReg(sc_regs[ri]);
                }
                self.syscallInst();
                if (inst.dest != 0) self.storeRegToVreg(0, inst.dest);
            },
            .call_malloc => {
                self.loadVregToReg(inst.args[0], 7);
                self.emitCallReloc(.malloc_fn, 0);
                if (inst.dest != 0) self.storeRegToVreg(0, inst.dest);
            },
            .call_free => {
                self.loadVregToReg(inst.args[0], 7);
                self.emitCallReloc(.free_fn, 0);
                if (inst.dest != 0) self.storeRegToVreg(0, inst.dest);
            },
            .call_array_free => {
                self.loadVregToReg(inst.args[0], 7);
                self.emit8(0x48);
                self.emit8(0x85);
                self.emit8(0xFF); // test rdi, rdi
                const sk = self.emitJccReloc(0x4, .code_offset, 0, fi);
                self.emitPtrTrap(7);
                self.pushReg(7);
                self.emit8(0x48);
                self.emit8(0x8B);
                self.emit8(0x7F);
                self.emit8(0x10); // mov rdi, [rdi + 16] (data_ptr)
                self.emitCallReloc(.free_fn, 0);
                self.popReg(7);
                self.emitCallReloc(.free_fn, 0);
                self.relocs[sk].target_id = self.code_len;
                if (inst.dest != 0) {
                    self.xorReg(0, 0);
                    self.storeRegToVreg(0, inst.dest);
                }
            },
            .call_ptr_add => {
                var add_inst = inst;
                add_inst.op = .add;
                add_inst.src1 = inst.args[0];
                add_inst.src2 = inst.args[1];
                self.compileRegBinOp(add_inst);
            },
            .call_read_byte => {
                if (!self.emitFoldedMemAccess(inst, false)) {
                    const ptr_reg: u8 = self.vregPhys(inst.args[0]) orelse blk: {
                        self.loadVregToReg(inst.args[0], 0);
                        break :blk 0;
                    };
                    if (!inst.unchecked_access) self.emitPtrTrapN(ptr_reg, 1);
                    const dst_reg: u8 = self.vregPhys(inst.dest) orelse 0;
                    self.emitMemLoadByte(dst_reg, ptr_reg);
                    if (inst.dest != 0 and self.vregPhys(inst.dest) == null) self.storeRegToVreg(dst_reg, inst.dest);
                }
            },
            .call_write_byte => if (self.emitFoldedMemAccess(inst, true)) {} else {
                const ptr_reg: u8 = self.vregPhys(inst.args[0]) orelse blk: {
                    self.loadVregToReg(inst.args[0], 0);
                    break :blk 0;
                };
                if (!inst.unchecked_access) self.emitPtrTrapN(ptr_reg, 1);
                const val_v = inst.args[1];
                if (val_v > 0 and val_v < MAX_VREGS and self.vreg_const_known[val_v]) {
                    const imm8: u8 = @truncate(@as(u64, @bitCast(self.vreg_const_imm[val_v])));
                    self.emitMemStoreByteImm(ptr_reg, imm8);
                } else {
                    const val_reg: u8 = self.vregPhys(val_v) orelse blk_v: {
                        self.loadVregToReg(val_v, 1);
                        break :blk_v 1;
                    };
                    self.emitMemStoreByte(ptr_reg, val_reg);
                }
                if (inst.dest != 0) {
                    if (self.vregPhys(inst.dest)) |dr| {
                        self.xorReg(dr, dr);
                    } else {
                        self.xorReg(0, 0);
                        self.storeRegToVreg(0, inst.dest);
                    }
                }
            },
            .call_array_new => {
                self.loadVregToReg(inst.args[0], 7);
                self.emitCallReloc(.array_new_fn, 0);
                if (inst.dest != 0) self.storeRegToVreg(0, inst.dest);
            },
            .call_array_push => {
                self.emitRegArgsLoad(&inst.args, 2);
                self.emitCallReloc(.array_push_fn, 0);
                if (inst.dest != 0) self.storeRegToVreg(0, inst.dest);
            },
            .call_array_get => {
                self.emitRegArgsLoad(&inst.args, 2);
                self.emitPtrTrap(7);
                self.emit8(0x48);
                self.emit8(0x3B);
                self.emit8(0x37); // cmp rsi, [rdi] (unsigned idx < len)
                const ag_ok = self.emitJccReloc(0x2, .code_offset, 0, 0); // jb ok
                self.emit8(0x0F);
                self.emit8(0x0B); // ud2
                self.relocs[ag_ok].target_id = self.code_len;
                self.emit8(0x48);
                self.emit8(0x8B);
                self.emit8(0x57);
                self.emit8(0x10); // rdx = [rdi+16] (data ptr)
                const dst_reg: u8 = if (inst.dest != 0) (self.vregPhys(inst.dest) orelse 0) else 0;
                self.emitMemLoadIdxScaleDisp(dst_reg, 2, 6, 3, 0); // mov dst, [rdx + rsi*8]
                if (inst.dest != 0 and self.vregPhys(inst.dest) == null) self.storeRegToVreg(dst_reg, inst.dest);
            },
            .call_array_set => {
                self.emitRegArgsLoad(&inst.args, 3);
                self.emitCallReloc(.array_set_fn, 0);
                if (inst.dest != 0) self.storeRegToVreg(0, inst.dest);
            },
            .call_array_len => {
                const ptr_reg: u8 = self.vregPhys(inst.args[0]) orelse blk: {
                    self.loadVregToReg(inst.args[0], 0);
                    break :blk 0;
                };
                self.emitPtrTrap(ptr_reg);
                const dst_reg: u8 = self.vregPhys(inst.dest) orelse 0;
                self.emitMemLoadDisp(dst_reg, ptr_reg, 0);
                if (inst.dest != 0 and self.vregPhys(inst.dest) == null) self.storeRegToVreg(dst_reg, inst.dest);
            },
            .call_memcpy => {
                self.emitRegArgsLoad(&inst.args, 3); // rdi=dst, rsi=src, rdx=len
                self.emit8(0x48);
                self.emit8(0x85);
                self.emit8(0xD2); // test rdx, rdx
                const len_nonneg = self.emitJccReloc(0x9, .code_offset, 0, fi); // jns
                self.emit8(0x0F);
                self.emit8(0x0B); // ud2 on negative len
                self.relocs[len_nonneg].target_id = self.code_len;
                const len_zero = self.emitJccReloc(0x4, .code_offset, 0, fi); // jz skip
                self.emitCheckPtrLenRegs(7, 2);
                self.emitCheckPtrLenRegs(6, 2);
                self.relocs[len_zero].target_id = self.code_len;
                self.movRegReg(1, 2); // rcx = len
                self.pushReg(7);
                self.emitByteCopy();
                self.popReg(0);
                if (inst.dest != 0) self.storeRegToVreg(0, inst.dest);
            },
            .call_memset => {
                self.emitRegArgsLoad(&inst.args, 3); // rdi=dst, rsi=val, rdx=len
                self.emit8(0x48);
                self.emit8(0x85);
                self.emit8(0xD2); // test rdx, rdx
                const ms_nonneg = self.emitJccReloc(0x9, .code_offset, 0, fi);
                self.emit8(0x0F);
                self.emit8(0x0B);
                self.relocs[ms_nonneg].target_id = self.code_len;
                const ms_zero = self.emitJccReloc(0x4, .code_offset, 0, fi);
                self.emitCheckPtrLenRegs(7, 2);
                self.relocs[ms_zero].target_id = self.code_len;
                self.movRegReg(0, 6); // rax = val
                self.movRegReg(1, 2); // rcx = len
                self.pushReg(7);
                self.emit8(0xFC);
                self.emit8(0xF3);
                self.emit8(0xAA);
                self.popReg(0);
                if (inst.dest != 0) self.storeRegToVreg(0, inst.dest);
            },
            .call_sha256 => {
                // @sha256(data, len, out): rdi=data, rsi=len, rdx=out, rcx=&K.
                self.emitRegArgsLoad(&inst.args, 3);
                // Reject a negative length (fail closed; no silent wrap).
                self.emit8(0x48);
                self.emit8(0x85);
                self.emit8(0xF6); // test rsi, rsi
                const sha_nonneg = self.emitJccReloc(0x9, .code_offset, 0, fi); // jns
                self.emit8(0x0F);
                self.emit8(0x0B); // ud2
                self.relocs[sha_nonneg].target_id = self.code_len;
                // Bounds-check data[0..len] and out[0..32] before the call.
                self.emitCheckPtrLenRegs(7, 6); // chk_ptr_n(data, len)
                self.mov64imm(0, 32); // rax = 32
                self.emitCheckPtrLenRegs(2, 0); // chk_ptr_n(out, 32)
                // rcx = &K (round constants reserved in rodata during setup).
                self.leaRipRodataOffset(1, self.sha256_k_rodata_off);
                self.emitCallReloc(.sha256_fn, 0);
                // @sha256 returns void; nothing to store.
            },

            // ── Strings ──
            .call_string_new => {
                if (inst.arg_count >= 2) {
                    self.emitRegArgsLoad(&inst.args, 2); // rdi = ptr, rsi = len
                    self.mov64imm(11, 0x7FFF_FFFF);
                    self.emit8(0x4C);
                    self.emit8(0x39);
                    self.emit8(0xDE); // cmp rsi, r11
                    const sn_ok = self.emitJccReloc(0x6, .code_offset, 0, fi); // jbe (unsigned: rejects < 0 and > 2GB)
                    self.emit8(0x0F);
                    self.emit8(0x0B);
                    self.relocs[sn_ok].target_id = self.code_len;
                    self.emit8(0x48);
                    self.emit8(0x85);
                    self.emit8(0xF6); // test rsi, rsi
                    const sn_zero = self.emitJccReloc(0x4, .code_offset, 0, fi);
                    self.emitCheckPtrLenRegs(7, 6);
                    self.relocs[sn_zero].target_id = self.code_len;
                    self.pushReg(7); // ptr
                    self.pushReg(6); // len
                    self.emit8(0x48);
                    self.emit8(0x8D);
                    self.emit8(0x7E);
                    self.emit8(0x09); // lea rdi, [rsi + 9]
                } else {
                    self.loadVregToReg(inst.args[0], 6);
                    self.emitPtrTrap(6);
                    self.emit8(0x48);
                    self.emit8(0x8B);
                    self.emit8(0x46);
                    self.emit8(0xF8); // rax = [rsi - 8]
                    self.pushReg(6); // ptr
                    self.pushReg(0); // len
                    self.emit8(0x48);
                    self.emit8(0x8D);
                    self.emit8(0x78);
                    self.emit8(0x09); // lea rdi, [rax + 9]
                }
                self.emitCallReloc(.malloc_fn, 0);
                self.emitTestRegZeroTrap(0);
                self.popReg(1); // rcx = len
                self.popReg(6); // rsi = src
                self.emit8(0x48);
                self.emit8(0x89);
                self.emit8(0x08); // [rax] = len
                self.emit8(0x48);
                self.emit8(0x8D);
                self.emit8(0x78);
                self.emit8(0x08);
                self.pushReg(7);
                self.emitByteCopy();
                self.emit8(0xC6);
                self.emit8(0x07);
                self.emit8(0x00);
                self.popReg(0);
                if (inst.dest != 0) self.storeRegToVreg(0, inst.dest);
            },
            .call_string_len => {
                const ptr_reg: u8 = self.vregPhys(inst.args[0]) orelse blk: {
                    self.loadVregToReg(inst.args[0], 0);
                    break :blk 0;
                };
                self.emitPtrTrap(ptr_reg);
                const dst_reg: u8 = self.vregPhys(inst.dest) orelse 0;
                self.emitMemLoadDisp(dst_reg, ptr_reg, -8);
                if (inst.dest != 0 and self.vregPhys(inst.dest) == null) self.storeRegToVreg(dst_reg, inst.dest);
            },
            .call_string_sub, .call_string_slice => {
                self.emitRegArgsLoad(&inst.args, 3); // rdi = str, rsi = start, rdx = len_or_end
                self.emitPtrTrap(7);
                self.emit8(0x4C);
                self.emit8(0x8B);
                self.emit8(0x47);
                self.emit8(0xF8); // mov r8, [rdi - 8] (hay_len)
                // Clamp start >= 0 and start <= hay_len
                self.emit8(0x48);
                self.emit8(0x85);
                self.emit8(0xF6);
                self.emit8(0x79);
                self.emit8(0x02);
                self.xorReg(6, 6);
                self.emit8(0x4C);
                self.emit8(0x39);
                self.emit8(0xC6); // cmp rsi, r8
                self.emit8(0x76);
                self.emit8(0x03);
                self.movRegReg(6, 8);
                // r9 = hay_len - start (available bytes)
                self.movRegReg(9, 8);
                self.emit8(0x49);
                self.emit8(0x29);
                self.emit8(0xF1); // sub r9, rsi
                if (inst.op == .call_string_slice) {
                    self.emit8(0x48);
                    self.emit8(0x29);
                    self.emit8(0xF2); // sub rdx, rsi
                }
                // Clamp len >= 0 and len <= r9
                self.emit8(0x48);
                self.emit8(0x85);
                self.emit8(0xD2);
                self.emit8(0x79);
                self.emit8(0x02);
                self.xorReg(2, 2);
                self.emit8(0x4C);
                self.emit8(0x39);
                self.emit8(0xCA); // cmp rdx, r9
                self.emit8(0x76);
                self.emit8(0x03);
                self.movRegReg(2, 9);
                // src_ptr = rdi + rsi
                self.emit8(0x48);
                self.emit8(0x01);
                self.emit8(0xF7);
                self.pushReg(7);
                self.pushReg(2);
                self.emit8(0x48);
                self.emit8(0x8D);
                self.emit8(0x7A);
                self.emit8(0x09); // lea rdi, [rdx + 9]
                self.emitCallReloc(.malloc_fn, 0);
                self.emitTestRegZeroTrap(0);
                self.popReg(1); // rcx = len
                self.popReg(6); // rsi = src_ptr
                self.emit8(0x48);
                self.emit8(0x89);
                self.emit8(0x08); // [rax] = len
                self.emit8(0x48);
                self.emit8(0x8D);
                self.emit8(0x78);
                self.emit8(0x08);
                self.pushReg(7);
                self.emitByteCopy();
                self.emit8(0xC6);
                self.emit8(0x07);
                self.emit8(0x00);
                self.popReg(0);
                if (inst.dest != 0) self.storeRegToVreg(0, inst.dest);
            },
            .call_string_char_at => {
                self.emitRegArgsLoad(&inst.args, 2); // rdi = str, rsi = idx
                self.emitPtrTrap(7);
                self.emit8(0x48);
                self.emit8(0x3B);
                self.emit8(0x77);
                self.emit8(0xF8); // cmp rsi, [rdi - 8]
                const ca_ok = self.emitJccReloc(0x2, .code_offset, 0, fi); // jb
                self.emit8(0x0F);
                self.emit8(0x0B); // ud2
                self.relocs[ca_ok].target_id = self.code_len;
                self.emit8(0x48);
                self.emit8(0x0F);
                self.emit8(0xB6);
                self.emit8(0x04);
                self.emit8(0x37); // movzx rax, byte [rdi + rsi]
                if (inst.dest != 0) self.storeRegToVreg(0, inst.dest);
            },
            .call_string_concat => {
                self.emitRegArgsLoad(&inst.args, 2); // rdi = a, rsi = b
                self.emitPtrTrap(7);
                self.emitPtrTrap(6);
                self.emit8(0x48);
                self.emit8(0x8B);
                self.emit8(0x4F);
                self.emit8(0xF8); // rcx = len_a
                self.emit8(0x48);
                self.emit8(0x8B);
                self.emit8(0x56);
                self.emit8(0xF8); // rdx = len_b
                self.mov64imm(11, 0x7FFF_FFFF);
                self.emit8(0x4C);
                self.emit8(0x39);
                self.emit8(0xD9); // cmp rcx, r11
                const sc_ok1 = self.emitJccReloc(0x6, .code_offset, 0, fi);
                self.emit8(0x0F);
                self.emit8(0x0B);
                self.relocs[sc_ok1].target_id = self.code_len;
                self.emit8(0x4C);
                self.emit8(0x39);
                self.emit8(0xDA); // cmp rdx, r11
                const sc_ok2 = self.emitJccReloc(0x6, .code_offset, 0, fi);
                self.emit8(0x0F);
                self.emit8(0x0B);
                self.relocs[sc_ok2].target_id = self.code_len;
                self.pushReg(7); // a
                self.pushReg(6); // b
                self.pushReg(1); // len_a
                self.pushReg(2); // len_b
                self.emit8(0x48);
                self.emit8(0x8D);
                self.emit8(0x7C);
                self.emit8(0x0A);
                self.emit8(0x09); // lea rdi, [rdx + rcx + 9]
                self.emitCallReloc(.malloc_fn, 0);
                self.emitTestRegZeroTrap(0);
                self.popReg(2); // rdx = len_b
                self.popReg(1); // rcx = len_a
                self.emit8(0x4C);
                self.emit8(0x8D);
                self.emit8(0x14);
                self.emit8(0x11); // r10 = len_a + len_b
                self.emit8(0x4C);
                self.emit8(0x89);
                self.emit8(0x10); // [rax] = r10
                self.emit8(0x48);
                self.emit8(0x8D);
                self.emit8(0x78);
                self.emit8(0x08); // rdi = dst
                self.popReg(8); // b
                self.popReg(6); // a
                self.pushReg(7); // ret_str
                self.pushReg(2); // len_b
                self.pushReg(8); // b
                self.emitByteCopy();
                self.popReg(6); // b
                self.popReg(1); // len_b
                self.emitByteCopy();
                self.emit8(0xC6);
                self.emit8(0x07);
                self.emit8(0x00);
                self.popReg(0);
                if (inst.dest != 0) self.storeRegToVreg(0, inst.dest);
            },
            .call_string_eq => {
                self.emitRegArgsLoad(&inst.args, 2); // rdi = a, rsi = b
                self.emitPtrTrap(7);
                self.emitPtrTrap(6);
                self.emit8(0x48);
                self.emit8(0x8B);
                self.emit8(0x4E);
                self.emit8(0xF8);
                self.emit8(0x48);
                self.emit8(0x3B);
                self.emit8(0x4F);
                self.emit8(0xF8);
                const not_eq_reloc = self.emitJccReloc(0x5, .code_offset, 0, fi);
                self.emit8(0x48);
                self.emit8(0x85);
                self.emit8(0xC9);
                const empty_eq_reloc = self.emitJccReloc(0x4, .code_offset, 0, fi);
                self.emit8(0xFC);
                self.emit8(0xF3);
                self.emit8(0xA6);
                const cmps_neq_reloc = self.emitJccReloc(0x5, .code_offset, 0, fi);
                self.relocs[empty_eq_reloc].target_id = self.code_len;
                self.mov64imm(0, 1);
                const end_reloc = self.emitJmpReloc(.code_offset, 0, fi);
                const neq_pos = self.code_len;
                self.relocs[not_eq_reloc].target_id = neq_pos;
                self.relocs[cmps_neq_reloc].target_id = neq_pos;
                self.xorReg(0, 0);
                self.relocs[end_reloc].target_id = self.code_len;
                if (inst.dest != 0) self.storeRegToVreg(0, inst.dest);
            },
            .call_string_split => {
                self.emitRegArgsLoad(&inst.args, 2);
                self.emitCallReloc(.split_fn, 0);
                if (inst.dest != 0) self.storeRegToVreg(0, inst.dest);
            },
            .call_string_to_int => {
                self.loadVregToReg(inst.args[0], 6);
                self.emitPtrTrap(6);
                self.emit8(0x48);
                self.emit8(0x8B);
                self.emit8(0x4E);
                self.emit8(0xF8);
                self.xorReg(0, 0);
                self.xorReg(2, 2);
                self.emit8(0x48);
                self.emit8(0x85);
                self.emit8(0xC9);
                const done0 = self.emitJccReloc(0x4, .code_offset, 0, fi);
                self.emit8(0x80);
                self.emit8(0x3E);
                self.emit8('-');
                const not_neg = self.emitJccReloc(0x5, .code_offset, 0, fi);
                self.mov64imm(2, 1);
                self.emit8(0x48);
                self.emit8(0xFF);
                self.emit8(0xC6);
                self.emit8(0x48);
                self.emit8(0xFF);
                self.emit8(0xC9);
                self.relocs[not_neg].target_id = self.code_len;
                const loop_top = self.code_len;
                self.emit8(0x48);
                self.emit8(0x85);
                self.emit8(0xC9);
                const done1 = self.emitJccReloc(0x4, .code_offset, 0, fi);
                self.emit8(0x4C);
                self.emit8(0x0F);
                self.emit8(0xB6);
                self.emit8(0x06);
                self.emit8(0x49);
                self.emit8(0x83);
                self.emit8(0xE8);
                self.emit8('0');
                self.emit8(0x49);
                self.emit8(0x83);
                self.emit8(0xF8);
                self.emit8(9);
                const bad_digit = self.emitJccReloc(0x7, .code_offset, 0, fi);
                self.emit8(0x48);
                self.emit8(0x6B);
                self.emit8(0xC0);
                self.emit8(10);
                self.emit8(0x4C);
                self.emit8(0x01);
                self.emit8(0xC0);
                self.emit8(0x48);
                self.emit8(0xFF);
                self.emit8(0xC6);
                self.emit8(0x48);
                self.emit8(0xFF);
                self.emit8(0xC9);
                _ = self.emitJmpReloc(.code_offset, loop_top, fi);
                const done_pos = self.code_len;
                self.relocs[done0].target_id = done_pos;
                self.relocs[done1].target_id = done_pos;
                self.relocs[bad_digit].target_id = done_pos;
                self.emit8(0x48);
                self.emit8(0x85);
                self.emit8(0xD2);
                self.emit8(0x74);
                self.emit8(0x03);
                self.emit8(0x48);
                self.emit8(0xF7);
                self.emit8(0xD8);
                if (inst.dest != 0) self.storeRegToVreg(0, inst.dest);
            },
            .call_int_to_string => {
                self.loadVregToReg(inst.args[0], 0);
                self.pushReg(0);
                self.mov64imm(7, 40);
                self.emitCallReloc(.malloc_fn, 0);
                self.emitTestRegZeroTrap(0);
                self.movRegReg(7, 0);
                self.popReg(0);
                self.subRspImm(32);
                self.emit8(0x48);
                self.emit8(0x8D);
                self.emit8(0x74);
                self.emit8(0x24);
                self.emit8(31);
                self.emit8(0xC6);
                self.emit8(0x06);
                self.emit8(0x00);
                self.xorReg(8, 8);
                self.emit8(0x48);
                self.emit8(0x85);
                self.emit8(0xC0);
                self.emit8(0x79);
                self.emit8(0x09);
                self.emit8(0x48);
                self.emit8(0xF7);
                self.emit8(0xD8);
                self.mov64imm(8, 1);
                const div_l = self.code_len;
                self.mov64imm(9, 10);
                self.xorReg(2, 2);
                self.emit8(0x49);
                self.emit8(0xF7);
                self.emit8(0xF1);
                self.emit8(0x80);
                self.emit8(0xC2);
                self.emit8('0');
                self.emit8(0x48);
                self.emit8(0xFF);
                self.emit8(0xCE);
                self.emit8(0x88);
                self.emit8(0x16);
                self.emit8(0x48);
                self.emit8(0x85);
                self.emit8(0xC0);
                _ = self.emitJccReloc(0x5, .code_offset, div_l, fi);
                self.emit8(0x4D);
                self.emit8(0x85);
                self.emit8(0xC0);
                const skip_m = self.emitJccReloc(0x4, .code_offset, 0, fi);
                self.emit8(0x48);
                self.emit8(0xFF);
                self.emit8(0xCE);
                self.emit8(0xC6);
                self.emit8(0x06);
                self.emit8('-');
                self.relocs[skip_m].target_id = self.code_len;
                self.emit8(0x48);
                self.emit8(0x8D);
                self.emit8(0x4C);
                self.emit8(0x24);
                self.emit8(31);
                self.emit8(0x48);
                self.emit8(0x29);
                self.emit8(0xF1);
                self.emit8(0x48);
                self.emit8(0x89);
                self.emit8(0x0F);
                self.emit8(0x48);
                self.emit8(0x83);
                self.emit8(0xC7);
                self.emit8(0x08);
                self.pushReg(7);
                self.emit8(0x48);
                self.emit8(0xFF);
                self.emit8(0xC1);
                self.emitByteCopy();
                self.popReg(0);
                self.addRspImm(32);
                if (inst.dest != 0) self.storeRegToVreg(0, inst.dest);
            },

            // ── Filesystem & Clock I/O ──
            .call_open => {
                self.loadVregToReg(inst.args[0], 0);
                self.pushReg(0);
                self.loadVregToReg(inst.args[1], 0);
                self.pushReg(0);
                if (inst.arg_count >= 3) {
                    self.loadVregToReg(inst.args[2], 2);
                } else {
                    self.mov64imm(2, 0o644);
                }
                self.popReg(6);
                self.popReg(7);
                self.emitPtrTrap(7);
                self.mov64imm(0, 2);
                self.syscallInst();
                if (inst.dest != 0) self.storeRegToVreg(0, inst.dest);
            },
            .call_read, .call_sock_recv => {
                self.loadVregToReg(inst.args[0], 0);
                self.pushReg(0);
                self.loadVregToReg(inst.args[1], 0);
                self.pushReg(0);
                self.loadVregToReg(inst.args[2], 2);
                self.popReg(6);
                self.popReg(7);
                self.emit8(0x48);
                self.emit8(0x85);
                self.emit8(0xD2); // test rdx, rdx
                const rd_nonneg = self.emitJccReloc(0x9, .code_offset, 0, fi); // jns
                self.emit8(0x0F);
                self.emit8(0x0B); // ud2
                self.relocs[rd_nonneg].target_id = self.code_len;
                const rd_zero = self.emitJccReloc(0x4, .code_offset, 0, fi); // jz
                self.emitCheckPtrLenRegs(6, 2);
                self.relocs[rd_zero].target_id = self.code_len;
                self.xorReg(0, 0);
                self.syscallInst();
                if (inst.dest != 0) self.storeRegToVreg(0, inst.dest);
            },
            .call_write, .call_sock_send => {
                self.loadVregToReg(inst.args[0], 0);
                self.pushReg(0);
                self.loadVregToReg(inst.args[1], 0);
                self.pushReg(0);
                self.loadVregToReg(inst.args[2], 2);
                self.popReg(6);
                self.popReg(7);
                self.emit8(0x48);
                self.emit8(0x85);
                self.emit8(0xD2); // test rdx, rdx
                const wr_nonneg = self.emitJccReloc(0x9, .code_offset, 0, fi); // jns
                self.emit8(0x0F);
                self.emit8(0x0B); // ud2
                self.relocs[wr_nonneg].target_id = self.code_len;
                const wr_zero = self.emitJccReloc(0x4, .code_offset, 0, fi); // jz
                self.emitCheckPtrLenRegs(6, 2);
                self.relocs[wr_zero].target_id = self.code_len;
                self.mov64imm(0, 1);
                self.syscallInst();
                if (inst.dest != 0) self.storeRegToVreg(0, inst.dest);
            },
            // Positional read: pread(fd, buf, count, offset) -> bytes read.
            // Stateless (does not mutate the shared file offset) and therefore
            // safe to call concurrently from multiple OS threads on one fd —
            // the primitive PB-scale multi-shard streaming ingest relies on.
            // Args map to the Linux syscall ABI: rdi=fd, rsi=buf, rdx=count,
            // r10=offset, rax=17 (SYS_pread64). Mirrors call_read's fail-closed
            // negative-count trap and pointer/length bounds check.
            .call_pread => {
                self.loadVregToReg(inst.args[0], 0);
                self.pushReg(0); // fd
                self.loadVregToReg(inst.args[1], 0);
                self.pushReg(0); // buf
                self.loadVregToReg(inst.args[3], 0);
                self.pushReg(0); // offset
                self.loadVregToReg(inst.args[2], 2); // count -> rdx
                self.popReg(10); // offset -> r10
                self.popReg(6); // buf -> rsi
                self.popReg(7); // fd -> rdi
                self.emit8(0x48);
                self.emit8(0x85);
                self.emit8(0xD2); // test rdx, rdx
                const prd_nonneg = self.emitJccReloc(0x9, .code_offset, 0, fi); // jns
                self.emit8(0x0F);
                self.emit8(0x0B); // ud2
                self.relocs[prd_nonneg].target_id = self.code_len;
                const prd_zero = self.emitJccReloc(0x4, .code_offset, 0, fi); // jz
                self.emitCheckPtrLenRegs(6, 2);
                self.relocs[prd_zero].target_id = self.code_len;
                self.mov64imm(0, 17); // SYS_pread64
                self.syscallInst();
                if (inst.dest != 0) self.storeRegToVreg(0, inst.dest);
            },
            // Positional write: pwrite(fd, buf, count, offset) -> bytes written.
            // rdi=fd, rsi=buf, rdx=count, r10=offset, rax=18 (SYS_pwrite64).
            .call_pwrite => {
                self.loadVregToReg(inst.args[0], 0);
                self.pushReg(0); // fd
                self.loadVregToReg(inst.args[1], 0);
                self.pushReg(0); // buf
                self.loadVregToReg(inst.args[3], 0);
                self.pushReg(0); // offset
                self.loadVregToReg(inst.args[2], 2); // count -> rdx
                self.popReg(10); // offset -> r10
                self.popReg(6); // buf -> rsi
                self.popReg(7); // fd -> rdi
                self.emit8(0x48);
                self.emit8(0x85);
                self.emit8(0xD2); // test rdx, rdx
                const pwr_nonneg = self.emitJccReloc(0x9, .code_offset, 0, fi); // jns
                self.emit8(0x0F);
                self.emit8(0x0B); // ud2
                self.relocs[pwr_nonneg].target_id = self.code_len;
                const pwr_zero = self.emitJccReloc(0x4, .code_offset, 0, fi); // jz
                self.emitCheckPtrLenRegs(6, 2);
                self.relocs[pwr_zero].target_id = self.code_len;
                self.mov64imm(0, 18); // SYS_pwrite64
                self.syscallInst();
                if (inst.dest != 0) self.storeRegToVreg(0, inst.dest);
            },
            // Reposition file offset: lseek(fd, offset, whence) -> new offset.
            // rdi=fd, rsi=offset, rdx=whence, rax=8 (SYS_lseek).
            .call_lseek => {
                self.loadVregToReg(inst.args[0], 0);
                self.pushReg(0); // fd
                self.loadVregToReg(inst.args[1], 0);
                self.pushReg(0); // offset
                self.loadVregToReg(inst.args[2], 2); // whence -> rdx
                self.popReg(6); // offset -> rsi
                self.popReg(7); // fd -> rdi
                self.mov64imm(0, 8); // SYS_lseek
                self.syscallInst();
                if (inst.dest != 0) self.storeRegToVreg(0, inst.dest);
            },
            .call_close => {
                self.loadVregToReg(inst.args[0], 7);
                self.mov64imm(0, 3);
                self.syscallInst();
                if (inst.dest != 0) self.storeRegToVreg(0, inst.dest);
            },
            .call_unlink => {
                self.loadVregToReg(inst.args[0], 7);
                self.emitPtrTrap(7);
                self.mov64imm(0, 87); // sys_unlink
                self.syscallInst();
                if (inst.dest != 0) self.storeRegToVreg(0, inst.dest);
            },
            .call_mkdir => {
                self.loadVregToReg(inst.args[0], 7);
                self.pushReg(7);
                self.loadVregToReg(inst.args[1], 6);
                self.popReg(7);
                self.emitPtrTrap(7);
                self.mov64imm(0, 83); // sys_mkdir
                self.syscallInst();
                if (inst.dest != 0) self.storeRegToVreg(0, inst.dest);
            },
            .call_getpid => {
                self.mov64imm(0, 39);
                self.syscallInst();
                if (inst.dest != 0) self.storeRegToVreg(0, inst.dest);
            },
            .call_getppid => {
                self.mov64imm(0, 110);
                self.syscallInst();
                if (inst.dest != 0) self.storeRegToVreg(0, inst.dest);
            },
            .call_getuid => {
                self.mov64imm(0, 102);
                self.syscallInst();
                if (inst.dest != 0) self.storeRegToVreg(0, inst.dest);
            },
            .call_term_size => {
                self.subRspImm(16);
                self.emit8(0xC7);
                self.emit8(0x04);
                self.emit8(0x24);
                self.emit32(0x00500018);
                self.xorReg(7, 7);
                self.mov64imm(6, 0x5413);
                self.movRegReg(2, 4);
                self.mov64imm(0, 16);
                self.syscallInst();
                self.emit8(0x0F);
                self.emit8(0xB7);
                self.emit8(0x04);
                self.emit8(0x24);
                self.emit8(0x48);
                self.emit8(0xC1);
                self.emit8(0xE0);
                self.emit8(0x10);
                self.emit8(0x0F);
                self.emit8(0xB7);
                self.emit8(0x54);
                self.emit8(0x24);
                self.emit8(0x02);
                self.emit8(0x48);
                self.emit8(0x09);
                self.emit8(0xD0);
                self.addRspImm(16);
                if (inst.dest != 0) self.storeRegToVreg(0, inst.dest);
            },
            .call_set_raw_mode => {
                self.subRspImm(64);
                self.xorReg(7, 7);
                self.mov64imm(6, 0x5401);
                self.movRegReg(2, 4);
                self.mov64imm(0, 16);
                self.syscallInst();
                self.loadVregToReg(inst.args[0], 1);
                self.emit8(0x48);
                self.emit8(0x85);
                self.emit8(0xC9);
                self.emit8(0x74);
                self.emit8(0x0D);
                self.emit8(0x81);
                self.emit8(0x64);
                self.emit8(0x24);
                self.emit8(0x0C);
                self.emit32(0xFFFFFFF5);
                self.emit8(0xEB);
                self.emit8(0x0B);
                self.emit8(0x81);
                self.emit8(0x4C);
                self.emit8(0x24);
                self.emit8(0x0C);
                self.emit32(0x0000000A);
                self.xorReg(7, 7);
                self.mov64imm(6, 0x5402);
                self.movRegReg(2, 4);
                self.mov64imm(0, 16);
                self.syscallInst();
                self.addRspImm(64);
            },
            .call_read_key => {
                self.subRspImm(16);
                self.xorReg(7, 7);
                self.movRegReg(6, 4);
                self.mov64imm(2, 1);
                self.xorReg(0, 0);
                self.syscallInst();
                self.emit8(0x48);
                self.emit8(0x85);
                self.emit8(0xC0);
                self.emit8(0x7F);
                self.emit8(0x09);
                self.mov64imm(0, @as(u64, @bitCast(@as(i64, -1))));
                self.emit8(0xEB);
                self.emit8(0x04);
                self.emit8(0x0F);
                self.emit8(0xB6);
                self.emit8(0x04);
                self.emit8(0x24);
                self.addRspImm(16);
                if (inst.dest != 0) self.storeRegToVreg(0, inst.dest);
            },
            .call_tcp_socket => {
                self.mov64imm(7, 2);
                self.mov64imm(6, 1);
                self.xorReg(2, 2);
                self.mov64imm(0, 41);
                self.syscallInst();
                if (inst.dest != 0) self.storeRegToVreg(0, inst.dest);
            },
            .call_tcp_accept => {
                self.loadVregToReg(inst.args[0], 7);
                self.xorReg(6, 6);
                self.xorReg(2, 2);
                self.mov64imm(0, 43);
                self.syscallInst();
                if (inst.dest != 0) self.storeRegToVreg(0, inst.dest);
            },
            .call_tcp_listen => {
                // args: [0]=fd, [1]=port, [2]=backlog
                self.subRspImm(32);
                // zero sockaddr_in [rsp..rsp+16], set AF_INET(2)
                self.emit8(0x48);
                self.emit8(0xC7);
                self.emit8(0x04);
                self.emit8(0x24);
                self.emit32(0);
                self.emit8(0x48);
                self.emit8(0xC7);
                self.emit8(0x44);
                self.emit8(0x24);
                self.emit8(8);
                self.emit32(0);
                self.emit8(0x66);
                self.emit8(0xC7);
                self.emit8(0x04);
                self.emit8(0x24);
                self.emit8(2);
                self.emit8(0);
                // [rsp+24] = fd
                self.loadVregToReg(inst.args[0], 0);
                self.emit8(0x48);
                self.emit8(0x89);
                self.emit8(0x44);
                self.emit8(0x24);
                self.emit8(24);
                // [rsp+2] = htons(port)
                self.loadVregToReg(inst.args[1], 0);
                self.emit8(0x86);
                self.emit8(0xC4); // xchg al, ah
                self.emit8(0x66);
                self.emit8(0x89);
                self.emit8(0x44);
                self.emit8(0x24);
                self.emit8(2);
                // [rsp+16] = backlog > 0 ? backlog : 128
                self.loadVregToReg(inst.args[2], 0);
                self.emit8(0x48);
                self.emit8(0x85);
                self.emit8(0xC0); // test rax, rax
                const bl_ok = self.emitJccReloc(0xF, .code_offset, 0, fi); // jg
                self.mov64imm(0, 128);
                self.relocs[bl_ok].target_id = self.code_len;
                self.emit8(0x48);
                self.emit8(0x89);
                self.emit8(0x44);
                self.emit8(0x24);
                self.emit8(16);
                // dword [rsp+20] = 1 (SO_REUSEADDR)
                self.emit8(0xC7);
                self.emit8(0x44);
                self.emit8(0x24);
                self.emit8(20);
                self.emit32(1);
                // setsockopt(fd, 1, 2, rsp+20, 4)
                self.emit8(0x48);
                self.emit8(0x8B);
                self.emit8(0x7C);
                self.emit8(0x24);
                self.emit8(24); // mov rdi, [rsp+24]
                self.mov64imm(6, 1);
                self.mov64imm(2, 2);
                self.emit8(0x4C);
                self.emit8(0x8D);
                self.emit8(0x54);
                self.emit8(0x24);
                self.emit8(20); // lea r10, [rsp+20]
                self.mov64imm(8, 4);
                self.mov64imm(0, 54);
                self.syscallInst();
                // bind(fd, rsp, 16)
                self.emit8(0x48);
                self.emit8(0x8B);
                self.emit8(0x7C);
                self.emit8(0x24);
                self.emit8(24);
                self.movRegReg(6, 4);
                self.mov64imm(2, 16);
                self.mov64imm(0, 49);
                self.syscallInst();
                self.emit8(0x48);
                self.emit8(0x85);
                self.emit8(0xC0);
                const bind_fail = self.emitJccReloc(0x8, .code_offset, 0, fi); // js
                // listen(fd, backlog)
                self.emit8(0x48);
                self.emit8(0x8B);
                self.emit8(0x7C);
                self.emit8(0x24);
                self.emit8(24);
                self.emit8(0x48);
                self.emit8(0x8B);
                self.emit8(0x74);
                self.emit8(0x24);
                self.emit8(16);
                self.mov64imm(0, 50);
                self.syscallInst();
                self.relocs[bind_fail].target_id = self.code_len;
                self.addRspImm(32);
                if (inst.dest != 0) self.storeRegToVreg(0, inst.dest);
            },
            .call_tcp_connect => {
                // args: [0]=ip, [1]=port
                self.subRspImm(24);
                self.emit8(0x48);
                self.emit8(0xC7);
                self.emit8(0x04);
                self.emit8(0x24);
                self.emit32(0);
                self.emit8(0x48);
                self.emit8(0xC7);
                self.emit8(0x44);
                self.emit8(0x24);
                self.emit8(8);
                self.emit32(0);
                self.emit8(0x66);
                self.emit8(0xC7);
                self.emit8(0x04);
                self.emit8(0x24);
                self.emit8(2);
                self.emit8(0);
                // [rsp+4] = ip
                self.loadVregToReg(inst.args[0], 0);
                self.emit8(0x89);
                self.emit8(0x44);
                self.emit8(0x24);
                self.emit8(4);
                // [rsp+2] = htons(port)
                self.loadVregToReg(inst.args[1], 0);
                self.emit8(0x86);
                self.emit8(0xC4);
                self.emit8(0x66);
                self.emit8(0x89);
                self.emit8(0x44);
                self.emit8(0x24);
                self.emit8(2);
                // socket(2, 1, 0)
                self.mov64imm(7, 2);
                self.mov64imm(6, 1);
                self.xorReg(2, 2);
                self.mov64imm(0, 41);
                self.syscallInst();
                self.emit8(0x48);
                self.emit8(0x85);
                self.emit8(0xC0);
                const sock_fail = self.emitJccReloc(0x8, .code_offset, 0, fi); // js
                // [rsp+16] = fd
                self.emit8(0x48);
                self.emit8(0x89);
                self.emit8(0x44);
                self.emit8(0x24);
                self.emit8(16);
                self.movRegReg(7, 0);
                self.movRegReg(6, 4);
                self.mov64imm(2, 16);
                self.mov64imm(0, 42);
                self.syscallInst();
                self.emit8(0x48);
                self.emit8(0x85);
                self.emit8(0xC0);
                const conn_ok = self.emitJccReloc(0x9, .code_offset, 0, fi); // jns
                // save err in [rsp], close(fd), restore err
                self.emit8(0x48);
                self.emit8(0x89);
                self.emit8(0x04);
                self.emit8(0x24);
                self.emit8(0x48);
                self.emit8(0x8B);
                self.emit8(0x7C);
                self.emit8(0x24);
                self.emit8(16);
                self.mov64imm(0, 3);
                self.syscallInst();
                self.emit8(0x48);
                self.emit8(0x8B);
                self.emit8(0x04);
                self.emit8(0x24);
                const conn_err_done = self.emitJmpReloc(.code_offset, 0, fi);
                self.relocs[conn_ok].target_id = self.code_len;
                self.emit8(0x48);
                self.emit8(0x8B);
                self.emit8(0x44);
                self.emit8(0x24);
                self.emit8(16);
                self.relocs[conn_err_done].target_id = self.code_len;
                self.relocs[sock_fail].target_id = self.code_len;
                self.addRspImm(24);
                if (inst.dest != 0) self.storeRegToVreg(0, inst.dest);
            },
            .call_stat => {
                if (inst.arg_count >= 2) {
                    self.emitRegArgsLoad(&inst.args, 2);
                    self.emitPtrTrap(7);
                    self.mov64imm(11, 144);
                    self.emitCheckPtrLenRegs(6, 11);
                    self.mov64imm(0, 4);
                    self.syscallInst();
                } else {
                    self.loadVregToReg(inst.args[0], 7);
                    self.emitPtrTrap(7);
                    self.subRspImm(144);
                    self.movRegReg(6, 4);
                    self.mov64imm(0, 4);
                    self.syscallInst();
                    self.emit8(0x48);
                    self.emit8(0x8B);
                    self.emit8(0x44);
                    self.emit8(0x24);
                    self.emit8(48);
                    self.addRspImm(144);
                }
                if (inst.dest != 0) self.storeRegToVreg(0, inst.dest);
            },
            .call_work_item_id, .call_local_id, .call_group_id, .call_barrier => {
                // Host backends have one work group with one work item.
                if (inst.dest != 0) {
                    self.mov64imm(0, 0);
                    self.storeRegToVreg(0, inst.dest);
                }
            },
            .call_time_ns => {
                // clock_gettime(CLOCK_MONOTONIC=1, &ts)
                self.subRspImm(16);
                self.mov64imm(7, 1);
                self.movRegReg(6, 4);
                self.mov64imm(0, 228);
                self.syscallInst();
                // rax = ts.tv_sec * 1_000_000_000 + ts.tv_nsec
                self.emit8(0x48);
                self.emit8(0x8B);
                self.emit8(0x04);
                self.emit8(0x24); // mov rax, [rsp]
                self.emit8(0x48);
                self.emit8(0x69);
                self.emit8(0xC0);
                self.emit32(1000000000); // imul rax, rax, 1000000000
                self.emit8(0x48);
                self.emit8(0x03);
                self.emit8(0x44);
                self.emit8(0x24);
                self.emit8(0x08); // add rax, [rsp+8]
                self.addRspImm(16);
                if (inst.dest != 0) self.storeRegToVreg(0, inst.dest);
            },

            // ── Threads & Mutexes ──
            .call_thread_create => {
                const target_fi = self.resolveCallTarget(inst) orelse {
                    self.invalid_reference = true;
                    return;
                };
                // Atomically increment active thread count [DATA_VADDR + 0xA0] & invalidate single-thread heap cache
                self.emit8(0xF0);
                self.emit8(0x48);
                self.emit8(0x83);
                self.emit8(0x04);
                self.emit8(0x25);
                self.emit32(@intCast(DATA_VADDR + 0xA0));
                self.emit8(1); // lock add qword [DATA_VADDR + 0xA0], 1
                self.emit8(0x48);
                self.emit8(0xC7);
                self.emit8(0x04);
                self.emit8(0x25);
                self.emit32(@intCast(DATA_VADDR + 0xC0));
                self.emit32(0xFFFFFFFF);
                self.emit8(0x48);
                self.emit8(0xC7);
                self.emit8(0x04);
                self.emit8(0x25);
                self.emit32(@intCast(DATA_VADDR + 0xC8));
                self.emit32(0);
                self.loadVregToReg(inst.args[1], 0);
                self.pushReg(0);
                self.xorReg(7, 7);
                self.mov64imm(6, 0x11000); // 4 KiB PROT_NONE guard page + 64 KiB thread stack
                self.mov64imm(2, 3);
                self.mov64imm(10, 0x22);
                self.mov64imm(8, 0xFFFFFFFFFFFFFFFF);
                self.xorReg(9, 9);
                self.mov64imm(0, 9);
                self.syscallInst();
                // Check sys_mmap error (-4095..-1 unsigned > -4096)
                self.mov64imm(11, @bitCast(@as(i64, -4096)));
                self.emit8(0x4C);
                self.emit8(0x39);
                self.emit8(0xD8); // cmp rax, r11
                const tc_mmap_ok = self.emitJccReloc(0x6, .code_offset, 0, fi); // jbe
                self.emit8(0xF0);
                self.emit8(0x48);
                self.emit8(0x83);
                self.emit8(0x2C);
                self.emit8(0x25);
                self.emit32(@intCast(DATA_VADDR + 0xA0));
                self.emit8(1); // lock sub qword [DATA_VADDR + 0xA0], 1
                self.popReg(11);
                self.mov64imm(0, @bitCast(@as(i64, -1)));
                const tc_fail_done = self.emitJmpReloc(.code_offset, 0, fi);
                self.relocs[tc_mmap_ok].target_id = self.code_len;
                self.pushReg(0); // preserve stack base across mprotect
                self.movRegReg(7, 0);
                self.mov64imm(6, 0x1000);
                self.xorReg(2, 2); // PROT_NONE = 0
                self.mov64imm(0, 10); // SYS_mprotect
                self.syscallInst();
                self.popReg(0);
                self.emit8(0x48);
                self.emit8(0x8D);
                self.emit8(0xB0);
                self.emit32(0x11000 - 16);
                self.leaRipFn(0, target_fi);
                self.emit8(0x48);
                self.emit8(0x89);
                self.emit8(0x06);
                self.popReg(0);
                self.emit8(0x48);
                self.emit8(0x89);
                self.emit8(0x46);
                self.emit8(0x08);
                self.mov64imm(7, 0x711);
                self.xorReg(2, 2);
                self.mov64imm(0, 56);
                self.syscallInst();
                self.emit8(0x48);
                self.emit8(0x85);
                self.emit8(0xC0);
                const parent_jcc = self.emitJccReloc(0x5, .code_offset, 0, fi);
                self.popReg(0);
                self.popReg(7);
                self.emit8(0xFF);
                self.emit8(0xD0);
                // The child exits with its return value (mod 256) so that
                // @thread_join can report it: exit status lives in bits 8..15
                // of the wait status word.
                self.movRegReg(7, 0);
                self.emit8(0x48);
                self.emit8(0x83);
                self.emit8(0xE7);
                self.emit8(0xFF); // and rdi, 0xFF
                self.mov64imm(0, 60);
                self.syscallInst();
                const tc_done_pos = self.code_len;
                self.relocs[parent_jcc].target_id = tc_done_pos;
                self.relocs[tc_fail_done].target_id = tc_done_pos;
                if (inst.dest != 0) self.storeRegToVreg(0, inst.dest);
            },
            .call_thread_join => {
                self.loadVregToReg(inst.args[0], 7);
                // wait4(pid, &status, 0, 0): keep the status word on the stack
                self.emit8(0x48);
                self.emit8(0x83);
                self.emit8(0xEC);
                self.emit8(0x08); // sub rsp, 8
                self.movRegReg(6, 4); // mov rsi, rsp
                self.xorReg(2, 2);
                self.xorReg(10, 10);
                self.mov64imm(0, 61);
                self.syscallInst();
                // If wait4 succeeded (rax > 0), atomically decrement active thread count [DATA_VADDR + 0xA0]
                self.emit8(0x48);
                self.emit8(0x85);
                self.emit8(0xC0); // test rax, rax
                const tj_skip_dec = self.emitJccReloc(0xE, .code_offset, 0, fi); // jle
                self.emit8(0xF0);
                self.emit8(0x48);
                self.emit8(0x83);
                self.emit8(0x2C);
                self.emit8(0x25);
                self.emit32(@intCast(DATA_VADDR + 0xA0));
                self.emit8(1); // lock sub qword [DATA_VADDR + 0xA0], 1
                self.relocs[tj_skip_dec].target_id = self.code_len;
                self.emit8(0x48);
                self.emit8(0x8B);
                self.emit8(0x04);
                self.emit8(0x24); // mov rax, [rsp]
                self.emit8(0x48);
                self.emit8(0x83);
                self.emit8(0xC4);
                self.emit8(0x08); // add rsp, 8
                self.emit8(0x48);
                self.emit8(0xC1);
                self.emit8(0xE8);
                self.emit8(0x08); // shr rax, 8
                self.emit8(0x48);
                self.emit8(0x25);
                self.emit32(0xFF); // and rax, 0xFF
                if (inst.dest != 0) self.storeRegToVreg(0, inst.dest);
            },
            .call_mutex_create => {
                self.mov64imm(7, 16);
                self.emitCallReloc(.malloc_fn, 0);
                self.emitTestRegZeroTrap(0);
                self.emit8(0x48);
                self.emit8(0xC7);
                self.emit8(0x00);
                self.emit32(0); // mov qword [rax], 0
                self.emit8(0x48);
                self.emit8(0x83);
                self.emit8(0xC0);
                self.emit8(0x08); // add rax, 8
                if (inst.dest != 0) self.storeRegToVreg(0, inst.dest);
            },
            .call_mutex_lock => {
                self.loadVregToReg(inst.args[0], 7);
                self.emitPtrTrap(7);
                const retry = self.code_len;
                self.emit8(0xB8);
                self.emit32(1);
                self.emit8(0x87);
                self.emit8(0x47);
                self.emit8(0xF8);
                self.emit8(0x85);
                self.emit8(0xC0);
                const acq = self.emitJccReloc(0x4, .code_offset, 0, fi);
                self.pushReg(7);
                self.emit8(0x48);
                self.emit8(0x83);
                self.emit8(0xEF);
                self.emit8(0x08);
                self.xorReg(6, 6);
                self.mov64imm(2, 1);
                self.xorReg(10, 10);
                self.mov64imm(0, 202);
                self.syscallInst();
                self.popReg(7);
                _ = self.emitJmpReloc(.code_offset, retry, fi);
                self.relocs[acq].target_id = self.code_len;
                if (inst.dest != 0) {
                    self.xorReg(0, 0);
                    self.storeRegToVreg(0, inst.dest);
                }
            },
            .call_mutex_unlock => {
                self.loadVregToReg(inst.args[0], 7);
                self.emitPtrTrap(7);
                self.xorReg(0, 0);
                self.emit8(0x87);
                self.emit8(0x47);
                self.emit8(0xF8);
                self.emit8(0x48);
                self.emit8(0x83);
                self.emit8(0xEF);
                self.emit8(0x08);
                self.mov64imm(6, 1);
                self.mov64imm(2, 1);
                self.mov64imm(0, 202);
                self.syscallInst();
                if (inst.dest != 0) {
                    self.xorReg(0, 0);
                    self.storeRegToVreg(0, inst.dest);
                }
            },
            .call_argc => {
                self.mov64imm(0, DATA_VADDR);
                self.emit8(0x48);
                self.emit8(0x8B);
                self.emit8(0x00);
                if (inst.dest != 0) self.storeRegToVreg(0, inst.dest);
            },
            .call_argv => {
                self.loadVregToReg(inst.args[0], 1);
                self.mov64imm(0, DATA_VADDR);
                self.emit8(0x48);
                self.emit8(0x3B);
                self.emit8(0x08); // cmp rcx, [rax] (unsigned idx < argc)
                const argv_ok = self.emitJccReloc(0x2, .code_offset, 0, fi); // jb
                self.emit8(0x0F);
                self.emit8(0x0B); // ud2
                self.relocs[argv_ok].target_id = self.code_len;
                self.emit8(0x48);
                self.emit8(0x8B);
                self.emit8(0x40);
                self.emit8(0x08);
                self.emit8(0x48);
                self.emit8(0x8B);
                self.emit8(0x34);
                self.emit8(0xC8); // rsi = cstr
                self.emitTestRegZeroTrap(6);
                self.xorReg(1, 1);
                const sl_loop = self.code_len;
                self.emit8(0x80);
                self.emit8(0x3C);
                self.emit8(0x0E);
                self.emit8(0x00);
                const sl_done = self.emitJccReloc(0x4, .code_offset, 0, fi);
                self.emit8(0x48);
                self.emit8(0xFF);
                self.emit8(0xC1);
                _ = self.emitJmpReloc(.code_offset, sl_loop, fi);
                self.relocs[sl_done].target_id = self.code_len;
                self.pushReg(6);
                self.pushReg(1);
                self.emit8(0x48);
                self.emit8(0x8D);
                self.emit8(0x79);
                self.emit8(0x09); // lea rdi, [rcx + 9]
                self.emitCallReloc(.malloc_fn, 0);
                self.emitTestRegZeroTrap(0);
                self.popReg(1);
                self.popReg(6);
                self.emit8(0x48);
                self.emit8(0x89);
                self.emit8(0x08);
                self.emit8(0x48);
                self.emit8(0x8D);
                self.emit8(0x78);
                self.emit8(0x08);
                self.pushReg(7);
                self.emitByteCopy();
                self.emit8(0xC6);
                self.emit8(0x07);
                self.emit8(0x00);
                self.popReg(0);
                if (inst.dest != 0) self.storeRegToVreg(0, inst.dest);
            },

            // ── Floating-point print / parse / format / math ──
            .call_float_to_string => {
                self.loadVregToReg(inst.args[0], 7);
                self.emitCallReloc(.float_to_str_fn, 0);
                if (inst.dest != 0) self.storeRegToVreg(0, inst.dest);
            },
            .call_print_float, .call_println_float => {
                self.loadVregToReg(inst.args[0], 7);
                self.emitCallReloc(.float_to_str_fn, 0);
                self.movRegReg(6, 0);
                self.emitTestRegZeroTrap(6);
                self.emit8(0x48);
                self.emit8(0x8B);
                self.emit8(0x56);
                self.emit8(0xF8); // rdx = len
                self.mov64imm(0, 1);
                self.mov64imm(7, 1);
                self.syscallInst();
                // float_to_str returns allocation + 8 (past the string length).
                // free must receive the original allocation, not its interior.
                self.emitLeaRegDisp(7, 6, -8);
                self.emitCallReloc(.free_fn, 0);
                if (inst.op == .call_println_float) {
                    const nl_idx = self.addString("\n");
                    self.leaRipRodata(6, nl_idx);
                    self.mov64imm(0, 1);
                    self.mov64imm(7, 1);
                    self.mov64imm(2, 1);
                    self.syscallInst();
                }
                if (inst.dest != 0) {
                    self.xorReg(0, 0);
                    self.storeRegToVreg(0, inst.dest);
                }
            },
            .call_string_to_float => {
                self.loadVregToReg(inst.args[0], 7);
                self.emitCallReloc(.str_to_float_fn, 0);
                if (inst.dest != 0) self.storeRegToVreg(0, inst.dest);
            },
            .call_sqrt => {
                self.loadVregToReg(inst.args[0], 0);
                self.emit8(0x66);
                self.emit8(0x48);
                self.emit8(0x0F);
                self.emit8(0x6E);
                self.emit8(0xC0); // movq xmm0, rax
                self.emit8(0xF2);
                self.emit8(0x0F);
                self.emit8(0x51);
                self.emit8(0xC0); // sqrtsd xmm0, xmm0
                self.emit8(0x66);
                self.emit8(0x48);
                self.emit8(0x0F);
                self.emit8(0x7E);
                self.emit8(0xC0); // movq rax, xmm0
                if (inst.dest != 0) self.storeRegToVreg(0, inst.dest);
            },
            .call_fmin, .call_fmax => {
                self.loadVregToReg(inst.args[0], 0);
                self.emit8(0x66);
                self.emit8(0x48);
                self.emit8(0x0F);
                self.emit8(0x6E);
                self.emit8(0xC0); // movq xmm0, rax
                self.loadVregToReg(inst.args[1], 1);
                self.emit8(0x66);
                self.emit8(0x48);
                self.emit8(0x0F);
                self.emit8(0x6E);
                self.emit8(0xC9); // movq xmm1, rcx
                self.emit8(0xF2);
                self.emit8(0x0F);
                self.emit8(if (inst.op == .call_fmin) 0x5D else 0x5F);
                self.emit8(0xC1); // minsd/maxsd xmm0, xmm1
                self.emit8(0x66);
                self.emit8(0x48);
                self.emit8(0x0F);
                self.emit8(0x7E);
                self.emit8(0xC0); // movq rax, xmm0
                if (inst.dest != 0) self.storeRegToVreg(0, inst.dest);
            },
            .call_vec_exp_sum => self.emitVecExpSum(inst, fi),
            .call_vec_axpy, .call_vec_dot => {
                if (inst.op == .call_vec_axpy and inst.imm == 5) {
                    self.emitVecAdd(inst, fi);
                } else {
                    // Portable, sequential fallback. Prove both complete spans
                    // before touching memory; do not assume AVX or FMA support.
                    const axpy = inst.op == .call_vec_axpy;
                    const scaled_axpy = axpy and inst.imm == 4;
                    const scaled_dot = !axpy and inst.imm == 3;
                    const n_arg: usize = if (scaled_axpy) 4 else if (axpy or scaled_dot) 3 else 2;
                    const other_arg: usize = if (axpy) 2 else 1;
                    self.loadVregToReg(inst.args[n_arg], 1);
                    self.emit8(0x48);
                    self.emit8(0x85);
                    self.emit8(0xC9); // test rcx,rcx
                    const empty = self.emitJccReloc(0xE, .code_offset, 0, fi); // jle
                    // n*8 must fit in a positive signed span.
                    self.mov64imm(0, 0x0FFF_FFFF_FFFF_FFFF);
                    self.emit8(0x48);
                    self.emit8(0x39);
                    self.emit8(0xC1); // cmp rcx,rax
                    const size_ok = self.emitJccReloc(0x6, .code_offset, 0, fi); // jbe
                    self.emit8(0x0F);
                    self.emit8(0x0B);
                    self.relocs[size_ok].target_id = self.code_len;
                    self.emit8(0x48);
                    self.emit8(0xC1);
                    self.emit8(0xE1);
                    self.emit8(0x03); // shl rcx,3
                    self.loadVregToReg(inst.args[0], 0);
                    self.emitCheckPtrSpanCachedRegs(0, 1);
                    self.loadVregToReg(inst.args[other_arg], 0);
                    self.emitCheckPtrSpanCachedRegs(0, 1);
                    self.loadVregToReg(inst.args[0], 7);
                    self.loadVregToReg(inst.args[other_arg], 6);
                    self.loadVregToReg(inst.args[n_arg], 1);
                    if (scaled_dot) {
                        self.loadVregToReg(inst.args[2], 2);
                        self.emitBytes(&[_]u8{ 0x66, 0x48, 0x0F, 0x6E, 0xDA }); // movq xmm3,rdx
                        self.emitBytes(&[_]u8{ 0x66, 0x0F, 0x14, 0xDB }); // unpcklpd xmm3,xmm3
                    }
                    var no_tail_reloc: ?u32 = null;
                    var dot_no_tail_reloc: ?u32 = null;
                    var avx512_to_sse: ?u32 = null;
                    if (axpy) {
                        self.loadVregToReg(inst.args[1], 0);
                        self.emit8(0x66);
                        self.emit8(0x48);
                        self.emit8(0x0F);
                        self.emit8(0x6E);
                        self.emit8(0xC0); // xmm0=scale
                        if (scaled_axpy) {
                            self.loadVregToReg(inst.args[3], 0);
                            self.emitBytes(&[_]u8{ 0x66, 0x48, 0x0F, 0x6E, 0xE0 }); // movq xmm4,rax (second scale)
                        }
                        // A forward-overlapping destination observes earlier writes;
                        // that case must retain the scalar loop's ordering.
                        self.emit8(0x48);
                        self.emit8(0x39);
                        self.emit8(0xF7); // cmp rdi,rsi
                        const safe_order = self.emitJccReloc(0x6, .code_offset, 0, fi); // jbe
                        self.movRegReg(0, 7);
                        self.emit8(0x48);
                        self.emit8(0x29);
                        self.emit8(0xF0); // sub rax,rsi
                        self.movRegReg(2, 1);
                        self.emit8(0x48);
                        self.emit8(0xC1);
                        self.emit8(0xE2);
                        self.emit8(0x03); // shl rdx,3
                        self.emit8(0x48);
                        self.emit8(0x39);
                        self.emit8(0xD0); // cmp rax,rdx
                        const overlap = self.emitJccReloc(0x2, .code_offset, 0, fi); // jb scalar
                        self.relocs[safe_order].target_id = self.code_len;
                        if (self.cpu_simd_dispatch and inst.imm != 1) {
                            // AVX-512F processes eight f64 values per ZMM instruction.
                            // Keep very short spans on the AVX2/SSE2 paths, preserve
                            // source rounding (separate muls and add), and go directly
                            // to the SSE tail after the ZMM loop. `imm = 1` retains its
                            // existing FMA-specific dispatch below.
                            self.emitBytes(&[_]u8{ 0x80, 0x3C, 0x25 });
                            self.emit32(@intCast(DATA_VADDR + 0xBA));
                            self.emit8(0);
                            const no_avx512 = self.emitJccReloc(0x4, .code_offset, 0, fi);
                            self.emitBytes(&[_]u8{ 0x48, 0x83, 0xF9, 0x10 }); // cmp rcx,16
                            const short_avx512 = self.emitJccReloc(0x2, .code_offset, 0, fi); // jb AVX2
                            self.emitBytes(&[_]u8{ 0x62, 0xF2, 0xFD, 0x48, 0x19, 0xC0 }); // vbroadcastsd zmm0,xmm0
                            if (scaled_axpy) self.emitBytes(&[_]u8{ 0x62, 0xF2, 0xFD, 0x48, 0x19, 0xE4 }); // vbroadcastsd zmm4,xmm4
                            const avx512_loop = self.code_len;
                            self.emitBytes(&[_]u8{ 0x48, 0x83, 0xF9, 0x08 }); // cmp rcx,8
                            const avx512_tail = self.emitJccReloc(0x2, .code_offset, 0, fi); // jb tail
                            self.emitBytes(&[_]u8{ 0x62, 0xF1, 0xFD, 0x48, 0x10, 0x0E }); // vmovupd zmm1,[rsi]
                            self.emitBytes(&[_]u8{ 0x62, 0xF1, 0xF5, 0x48, 0x59, 0xC8 }); // vmulpd zmm1,zmm1,zmm0
                            if (scaled_axpy) self.emitBytes(&[_]u8{ 0x62, 0xF1, 0xF5, 0x48, 0x59, 0xCC }); // vmulpd zmm1,zmm1,zmm4
                            self.emitBytes(&[_]u8{ 0x62, 0xF1, 0xF5, 0x48, 0x58, 0x0F }); // vaddpd zmm1,zmm1,[rdi]
                            self.emitBytes(&[_]u8{ 0x62, 0xF1, 0xFD, 0x48, 0x11, 0x0F }); // vmovupd [rdi],zmm1
                            self.emitBytes(&[_]u8{ 0x48, 0x83, 0xC7, 0x40 }); // add rdi,64
                            self.emitBytes(&[_]u8{ 0x48, 0x83, 0xC6, 0x40 }); // add rsi,64
                            self.emitBytes(&[_]u8{ 0x48, 0x83, 0xE9, 0x08 }); // sub rcx,8
                            _ = self.emitJmpReloc(.code_offset, avx512_loop, fi);
                            self.relocs[avx512_tail].target_id = self.code_len;
                            self.emitBytes(&[_]u8{ 0xC5, 0xF8, 0x77 }); // vzeroupper before SSE2 tail
                            avx512_to_sse = self.emitJmpReloc(.code_offset, 0, fi);
                            self.relocs[no_avx512].target_id = self.code_len;
                            self.relocs[short_avx512].target_id = self.code_len;
                        }
                        if (self.cpu_simd_dispatch) {
                            // Runtime dispatch keeps one portable artifact: CPUs or
                            // kernels without YMM state take the SSE2 path below.
                            self.emit8(0x80);
                            self.emit8(0x3C);
                            self.emit8(0x25);
                            self.emit32(@intCast(DATA_VADDR + 0xB8));
                            self.emit8(0);
                            const sse = self.emitJccReloc(0x4, .code_offset, 0, fi);
                            var fma_to_sse: ?u32 = null;
                            if (inst.imm == 1) {
                                // `imm = 1` is reserved for IR that explicitly permits
                                // fused AXPY rounding. Automatic scalar AXPY uses `imm = 2`
                                // and retains the source's separate multiply/add rounding.
                                self.emit8(0x80);
                                self.emit8(0x3C);
                                self.emit8(0x25);
                                self.emit32(@intCast(DATA_VADDR + 0xB9));
                                self.emit8(0);
                                const no_fma = self.emitJccReloc(0x4, .code_offset, 0, fi);
                                // vbroadcastsd ymm0,xmm0
                                self.emit8(0xC4);
                                self.emit8(0xE2);
                                self.emit8(0x7D);
                                self.emit8(0x19);
                                self.emit8(0xC0);
                                const fma_loop = self.code_len;
                                self.emit8(0x48);
                                self.emit8(0x83);
                                self.emit8(0xF9);
                                self.emit8(0x08);
                                const fma_tail = self.emitJccReloc(0x2, .code_offset, 0, fi);
                                self.emit8(0xC5);
                                self.emit8(0xFD);
                                self.emit8(0x10);
                                self.emit8(0x0E); // vmovupd ymm1,[rsi]
                                self.emit8(0xC5);
                                self.emit8(0xFD);
                                self.emit8(0x10);
                                self.emit8(0x56);
                                self.emit8(0x20); // vmovupd ymm2,[rsi+32]
                                self.emit8(0xC4);
                                self.emit8(0xE2);
                                self.emit8(0xFD);
                                self.emit8(0xA8);
                                self.emit8(0x0F); // vfmadd213pd ymm1,ymm0,[rdi]
                                self.emit8(0xC4);
                                self.emit8(0xE2);
                                self.emit8(0xFD);
                                self.emit8(0xA8);
                                self.emit8(0x57);
                                self.emit8(0x20); // vfmadd213pd ymm2,ymm0,[rdi+32]
                                self.emit8(0xC5);
                                self.emit8(0xFD);
                                self.emit8(0x11);
                                self.emit8(0x0F); // vmovupd [rdi],ymm1
                                self.emit8(0xC5);
                                self.emit8(0xFD);
                                self.emit8(0x11);
                                self.emit8(0x57);
                                self.emit8(0x20); // vmovupd [rdi+32],ymm2
                                self.emit8(0x48);
                                self.emit8(0x83);
                                self.emit8(0xC7);
                                self.emit8(0x40);
                                self.emit8(0x48);
                                self.emit8(0x83);
                                self.emit8(0xC6);
                                self.emit8(0x40);
                                self.emit8(0x48);
                                self.emit8(0x83);
                                self.emit8(0xE9);
                                self.emit8(0x08);
                                _ = self.emitJmpReloc(.code_offset, fma_loop, fi);
                                self.relocs[fma_tail].target_id = self.code_len;
                                self.emit8(0xC5);
                                self.emit8(0xF8);
                                self.emit8(0x77); // vzeroupper
                                fma_to_sse = self.emitJmpReloc(.code_offset, 0, fi);
                                self.relocs[no_fma].target_id = self.code_len;
                            }
                            // AVX2-only path for CPUs that lack FMA3.
                            self.emit8(0xC4);
                            self.emit8(0xE2);
                            self.emit8(0x7D);
                            self.emit8(0x19);
                            self.emit8(0xC0);
                            if (scaled_axpy) self.emitBytes(&[_]u8{ 0xC4, 0xE2, 0x7D, 0x19, 0xE4 }); // vbroadcastsd ymm4,xmm4
                            const avx_loop = self.code_len;
                            self.emit8(0x48);
                            self.emit8(0x83);
                            self.emit8(0xF9);
                            self.emit8(0x08);
                            const avx_tail = self.emitJccReloc(0x2, .code_offset, 0, fi);
                            // Separate multiply and add retain scalar IEEE rounding.
                            self.emit8(0xC5);
                            self.emit8(0xFD);
                            self.emit8(0x10);
                            self.emit8(0x0E); // vmovupd ymm1,[rsi]
                            self.emit8(0xC5);
                            self.emit8(0xFD);
                            self.emit8(0x10);
                            self.emit8(0x56);
                            self.emit8(0x20); // vmovupd ymm2,[rsi+32]
                            self.emit8(0xC5);
                            self.emit8(0xF5);
                            self.emit8(0x59);
                            self.emit8(0xC8); // vmulpd ymm1,ymm1,ymm0
                            if (scaled_axpy) self.emitBytes(&[_]u8{ 0xC5, 0xF5, 0x59, 0xCC }); // vmulpd ymm1,ymm1,ymm4
                            self.emit8(0xC5);
                            self.emit8(0xED);
                            self.emit8(0x59);
                            self.emit8(0xD0); // vmulpd ymm2,ymm2,ymm0
                            if (scaled_axpy) self.emitBytes(&[_]u8{ 0xC5, 0xED, 0x59, 0xD4 }); // vmulpd ymm2,ymm2,ymm4
                            self.emit8(0xC5);
                            self.emit8(0xF5);
                            self.emit8(0x58);
                            self.emit8(0x0F); // vaddpd ymm1,ymm1,[rdi]
                            self.emit8(0xC5);
                            self.emit8(0xED);
                            self.emit8(0x58);
                            self.emit8(0x57);
                            self.emit8(0x20); // vaddpd ymm2,ymm2,[rdi+32]
                            self.emit8(0xC5);
                            self.emit8(0xFD);
                            self.emit8(0x11);
                            self.emit8(0x0F); // vmovupd [rdi],ymm1
                            self.emit8(0xC5);
                            self.emit8(0xFD);
                            self.emit8(0x11);
                            self.emit8(0x57);
                            self.emit8(0x20); // vmovupd [rdi+32],ymm2
                            self.emit8(0x48);
                            self.emit8(0x83);
                            self.emit8(0xC7);
                            self.emit8(0x40);
                            self.emit8(0x48);
                            self.emit8(0x83);
                            self.emit8(0xC6);
                            self.emit8(0x40);
                            self.emit8(0x48);
                            self.emit8(0x83);
                            self.emit8(0xE9);
                            self.emit8(0x08);
                            _ = self.emitJmpReloc(.code_offset, avx_loop, fi);
                            self.relocs[avx_tail].target_id = self.code_len;
                            self.emit8(0xC5);
                            self.emit8(0xF8);
                            self.emit8(0x77); // vzeroupper
                            const sse_tail = self.code_len;
                            if (fma_to_sse) |reloc| self.relocs[reloc].target_id = sse_tail;
                            if (avx512_to_sse) |reloc| self.relocs[reloc].target_id = sse_tail;
                            self.relocs[sse].target_id = sse_tail;
                        }
                        self.emit8(0x66);
                        self.emit8(0x0F);
                        self.emit8(0x14);
                        self.emit8(0xC0); // unpcklpd xmm0,xmm0
                        if (scaled_axpy) self.emitBytes(&[_]u8{ 0x66, 0x0F, 0x14, 0xE4 }); // unpcklpd xmm4,xmm4
                        // Process four elements per branch with two independent
                        // SSE2 registers, then leave the last 0..3 to the 2-wide
                        // and scalar tails. Overlap was excluded above.
                        const vector4_loop = self.code_len;
                        self.emit8(0x48);
                        self.emit8(0x83);
                        self.emit8(0xF9);
                        self.emit8(0x04); // cmp rcx,4
                        const vector2_tail = self.emitJccReloc(0x2, .code_offset, 0, fi);
                        self.emit8(0x66);
                        self.emit8(0x0F);
                        self.emit8(0x10);
                        self.emit8(0x0E); // movupd xmm1,[rsi]
                        self.emit8(0x66);
                        self.emit8(0x0F);
                        self.emit8(0x10);
                        self.emit8(0x56);
                        self.emit8(0x10); // movupd xmm2,[rsi+16]
                        self.emit8(0x66);
                        self.emit8(0x0F);
                        self.emit8(0x59);
                        self.emit8(0xC8); // mulpd xmm1,xmm0
                        if (scaled_axpy) self.emitBytes(&[_]u8{ 0x66, 0x0F, 0x59, 0xCC }); // mulpd xmm1,xmm4
                        self.emit8(0x66);
                        self.emit8(0x0F);
                        self.emit8(0x59);
                        self.emit8(0xD0); // mulpd xmm2,xmm0
                        if (scaled_axpy) self.emitBytes(&[_]u8{ 0x66, 0x0F, 0x59, 0xD4 }); // mulpd xmm2,xmm4
                        self.emit8(0x66);
                        self.emit8(0x0F);
                        self.emit8(0x10);
                        self.emit8(0x1F); // movupd xmm3,[rdi]
                        self.emit8(0x66);
                        self.emit8(0x0F);
                        self.emit8(0x58);
                        self.emit8(0xCB); // addpd xmm1,xmm3
                        self.emit8(0x66);
                        self.emit8(0x0F);
                        self.emit8(0x10);
                        self.emit8(0x5F);
                        self.emit8(0x10); // movupd xmm3,[rdi+16]
                        self.emit8(0x66);
                        self.emit8(0x0F);
                        self.emit8(0x58);
                        self.emit8(0xD3); // addpd xmm2,xmm3
                        self.emit8(0x66);
                        self.emit8(0x0F);
                        self.emit8(0x11);
                        self.emit8(0x0F); // movupd [rdi],xmm1
                        self.emit8(0x66);
                        self.emit8(0x0F);
                        self.emit8(0x11);
                        self.emit8(0x57);
                        self.emit8(0x10); // movupd [rdi+16],xmm2
                        self.emit8(0x48);
                        self.emit8(0x83);
                        self.emit8(0xC7);
                        self.emit8(0x20);
                        self.emit8(0x48);
                        self.emit8(0x83);
                        self.emit8(0xC6);
                        self.emit8(0x20);
                        self.emit8(0x48);
                        self.emit8(0x83);
                        self.emit8(0xE9);
                        self.emit8(0x04);
                        _ = self.emitJmpReloc(.code_offset, vector4_loop, fi);
                        self.relocs[vector2_tail].target_id = self.code_len;
                        const vector_loop = self.code_len;
                        self.emit8(0x48);
                        self.emit8(0x83);
                        self.emit8(0xF9);
                        self.emit8(0x02); // cmp rcx,2
                        const tail = self.emitJccReloc(0x2, .code_offset, 0, fi); // jb scalar tail
                        self.emit8(0x66);
                        self.emit8(0x0F);
                        self.emit8(0x10);
                        self.emit8(0x0E); // movupd xmm1,[rsi]
                        self.emit8(0x66);
                        self.emit8(0x0F);
                        self.emit8(0x59);
                        self.emit8(0xC8); // mulpd xmm1,xmm0
                        if (scaled_axpy) self.emitBytes(&[_]u8{ 0x66, 0x0F, 0x59, 0xCC }); // mulpd xmm1,xmm4
                        self.emit8(0x66);
                        self.emit8(0x0F);
                        self.emit8(0x10);
                        self.emit8(0x1F); // movupd xmm3,[rdi]
                        self.emit8(0x66);
                        self.emit8(0x0F);
                        self.emit8(0x58);
                        self.emit8(0xCB); // addpd xmm1,xmm3
                        self.emit8(0x66);
                        self.emit8(0x0F);
                        self.emit8(0x11);
                        self.emit8(0x0F); // movupd [rdi],xmm1
                        self.emit8(0x48);
                        self.emit8(0x83);
                        self.emit8(0xC7);
                        self.emit8(0x10);
                        self.emit8(0x48);
                        self.emit8(0x83);
                        self.emit8(0xC6);
                        self.emit8(0x10);
                        self.emit8(0x48);
                        self.emit8(0x83);
                        self.emit8(0xE9);
                        self.emit8(0x02);
                        _ = self.emitJmpReloc(.code_offset, vector_loop, fi);
                        self.relocs[tail].target_id = self.code_len;
                        self.relocs[overlap].target_id = self.code_len;
                        self.emit8(0x48);
                        self.emit8(0x85);
                        self.emit8(0xC9); // test rcx,rcx
                        no_tail_reloc = self.emitJccReloc(0x4, .code_offset, 0, fi);
                    } else {
                        if (inst.imm == 2 or inst.imm == 3) {
                            // Exact-order automatic dot: calculate two independent
                            // products with SSE2, then add the low and high lanes to
                            // the scalar accumulator in source order. This removes
                            // half the loop branches without reassociating the sum.
                            self.emit8(0x66);
                            self.emit8(0x0F);
                            self.emit8(0x57);
                            self.emit8(0xC0); // xorpd xmm0,xmm0
                            const exact_pair_loop = self.code_len;
                            self.emit8(0x48);
                            self.emit8(0x83);
                            self.emit8(0xF9);
                            self.emit8(0x02); // cmp rcx,2
                            const exact_pair_tail = self.emitJccReloc(0x2, .code_offset, 0, fi);
                            if (scaled_dot) {
                                self.emitBytes(&[_]u8{ 0x66, 0x0F, 0x28, 0xCB }); // movapd xmm1,xmm3 (scale)
                                self.emitBytes(&[_]u8{ 0x66, 0x0F, 0x59, 0x0F }); // mulpd xmm1,[rdi] (scale * a)
                                self.emitBytes(&[_]u8{ 0x66, 0x0F, 0x59, 0x0E }); // mulpd xmm1,[rsi] (* b)
                            } else {
                                self.emit8(0x66);
                                self.emit8(0x0F);
                                self.emit8(0x10);
                                self.emit8(0x0E); // movupd xmm1,[rsi]
                                self.emit8(0x66);
                                self.emit8(0x0F);
                                self.emit8(0x59);
                                self.emit8(0x0F); // mulpd xmm1,[rdi]
                            }
                            self.emit8(0xF2);
                            self.emit8(0x0F);
                            self.emit8(0x58);
                            self.emit8(0xC1); // addsd xmm0,xmm1 (product 0)
                            self.emit8(0x66);
                            self.emit8(0x0F);
                            self.emit8(0x15);
                            self.emit8(0xC9); // unpckhpd xmm1,xmm1 (product 1 -> low lane)
                            self.emit8(0xF2);
                            self.emit8(0x0F);
                            self.emit8(0x58);
                            self.emit8(0xC1); // addsd xmm0,xmm1 (product 1)
                            self.emit8(0x48);
                            self.emit8(0x83);
                            self.emit8(0xC7);
                            self.emit8(0x10); // add rdi,16
                            self.emit8(0x48);
                            self.emit8(0x83);
                            self.emit8(0xC6);
                            self.emit8(0x10); // add rsi,16
                            self.emit8(0x48);
                            self.emit8(0x83);
                            self.emit8(0xE9);
                            self.emit8(0x02); // sub rcx,2
                            _ = self.emitJmpReloc(.code_offset, exact_pair_loop, fi);
                            self.relocs[exact_pair_tail].target_id = self.code_len;
                            self.emit8(0x48);
                            self.emit8(0x85);
                            self.emit8(0xC9); // test rcx,rcx
                            dot_no_tail_reloc = self.emitJccReloc(0x4, .code_offset, 0, fi);
                        } else if (self.cpu_simd_dispatch and inst.imm == 1) {
                            self.emit8(0x80);
                            self.emit8(0x3C);
                            self.emit8(0x25);
                            self.emit32(@intCast(DATA_VADDR + 0xB8));
                            self.emit8(0);
                            const no_avx = self.emitJccReloc(0x4, .code_offset, 0, fi);
                            self.emit8(0x80);
                            self.emit8(0x3C);
                            self.emit8(0x25);
                            self.emit32(@intCast(DATA_VADDR + 0xB9));
                            self.emit8(0);
                            const no_fma = self.emitJccReloc(0x4, .code_offset, 0, fi);
                            const fma_to_tail = self.emitVecDotAvxLoop(fi, true);
                            self.relocs[no_fma].target_id = self.code_len;
                            const avx_to_tail = self.emitVecDotAvxLoop(fi, false);
                            const scalar_init = self.code_len;
                            self.emit8(0x66);
                            self.emit8(0x0F);
                            self.emit8(0x57);
                            self.emit8(0xC0); // xorpd xmm0,xmm0
                            const scalar_loop_start = self.code_len;
                            self.relocs[no_avx].target_id = scalar_init;
                            self.relocs[fma_to_tail].target_id = scalar_loop_start;
                            self.relocs[avx_to_tail].target_id = scalar_loop_start;
                        } else {
                            self.emit8(0x66);
                            self.emit8(0x0F);
                            self.emit8(0x57);
                            self.emit8(0xC0); // xorpd xmm0,xmm0
                        }
                        if (self.cpu_simd_dispatch and inst.imm == 1) {
                            self.emit8(0x48);
                            self.emit8(0x85);
                            self.emit8(0xC9); // test rcx,rcx (vector path may consume all elements)
                            dot_no_tail_reloc = self.emitJccReloc(0x4, .code_offset, 0, fi);
                        }
                    }
                    const loop = self.code_len;
                    if (axpy) {
                        self.emit8(0xF2);
                        self.emit8(0x0F);
                        self.emit8(0x10);
                        self.emit8(0x0E); // movsd xmm1,[rsi]
                        self.emit8(0xF2);
                        self.emit8(0x0F);
                        self.emit8(0x59);
                        self.emit8(0xC8); // mulsd xmm1,xmm0
                        if (scaled_axpy) self.emitBytes(&[_]u8{ 0xF2, 0x0F, 0x59, 0xCC }); // mulsd xmm1,xmm4
                        self.emit8(0xF2);
                        self.emit8(0x0F);
                        self.emit8(0x58);
                        self.emit8(0x0F); // addsd xmm1,[rdi]
                        self.emit8(0xF2);
                        self.emit8(0x0F);
                        self.emit8(0x11);
                        self.emit8(0x0F); // movsd [rdi],xmm1
                    } else if (scaled_dot) {
                        self.emitBytes(&[_]u8{ 0x66, 0x0F, 0x28, 0xCB }); // movapd xmm1,xmm3 (scale)
                        self.emitBytes(&[_]u8{ 0xF2, 0x0F, 0x59, 0x0F }); // mulsd xmm1,[rdi] (scale * a)
                        self.emitBytes(&[_]u8{ 0xF2, 0x0F, 0x59, 0x0E }); // mulsd xmm1,[rsi] (* b)
                        self.emitBytes(&[_]u8{ 0xF2, 0x0F, 0x58, 0xC1 }); // addsd xmm0,xmm1
                    } else {
                        self.emit8(0xF2);
                        self.emit8(0x0F);
                        self.emit8(0x10);
                        self.emit8(0x0E); // movsd xmm1,[rsi]
                        self.emit8(0xF2);
                        self.emit8(0x0F);
                        self.emit8(0x59);
                        self.emit8(0x0F); // mulsd xmm1,[rdi]
                        self.emit8(0xF2);
                        self.emit8(0x0F);
                        self.emit8(0x58);
                        self.emit8(0xC1); // addsd xmm0,xmm1
                    }
                    self.emit8(0x48);
                    self.emit8(0x83);
                    self.emit8(0xC7);
                    self.emit8(0x08);
                    self.emit8(0x48);
                    self.emit8(0x83);
                    self.emit8(0xC6);
                    self.emit8(0x08);
                    self.emit8(0x48);
                    self.emit8(0xFF);
                    self.emit8(0xC9);
                    _ = self.emitJccReloc(0x5, .code_offset, loop, fi); // jnz
                    if (!axpy) {
                        if (dot_no_tail_reloc) |reloc| self.relocs[reloc].target_id = self.code_len;
                        self.emit8(0x66);
                        self.emit8(0x48);
                        self.emit8(0x0F);
                        self.emit8(0x7E);
                        self.emit8(0xC0); // movq rax,xmm0
                    } else self.xorReg(0, 0);
                    const finished = self.emitJmpReloc(.code_offset, 0, fi);
                    self.relocs[empty].target_id = self.code_len;
                    if (no_tail_reloc) |reloc| self.relocs[reloc].target_id = self.code_len;
                    self.xorReg(0, 0);
                    self.relocs[finished].target_id = self.code_len;
                    if (inst.dest != 0) self.storeRegToVreg(0, inst.dest);
                }
            },
            .call_fabs => {
                self.loadVregToReg(inst.args[0], 0);
                self.mov64imm(1, 0x7FFF_FFFF_FFFF_FFFF);
                self.emit8(0x48);
                self.emit8(0x21);
                self.emit8(0xC8); // and rax, rcx
                if (inst.dest != 0) self.storeRegToVreg(0, inst.dest);
            },
            .call_floor, .call_ceil, .call_round => {
                // Baseline-SSE2 rounding for |x| < 2^52 using cvttsd2si / cvtsi2sd
                self.loadVregToReg(inst.args[0], 0);
                self.mov64imm(1, 0x7FFF_FFFF_FFFF_FFFF);
                self.emit8(0x48);
                self.emit8(0x21);
                self.emit8(0xC1); // rcx = |x| bits
                const r_done0 = self.emitJccReloc(0x4, .code_offset, 0, fi); // jz (preserve +-0.0)
                self.mov64imm(2, 0x4330_0000_0000_0000); // 2^52
                self.emit8(0x48);
                self.emit8(0x39);
                self.emit8(0xD1); // cmp rcx, rdx
                const r_done1 = self.emitJccReloc(0x3, .code_offset, 0, fi); // jae (|x|>=2^52 or Inf/NaN)

                self.mov64imm(8, 0x3FF0_0000_0000_0000); // 1.0
                self.emit8(0x66);
                self.emit8(0x49);
                self.emit8(0x0F);
                self.emit8(0x6E);
                self.emit8(0xD8); // movq xmm3, r8 (1.0)

                if (inst.op == .call_round) {
                    self.mov64imm(10, 0x8000_0000_0000_0000);
                }

                if (inst.op == .call_floor or inst.op == .call_ceil) {
                    self.emit8(0x66);
                    self.emit8(0x48);
                    self.emit8(0x0F);
                    self.emit8(0x6E);
                    self.emit8(0xC0); // movq xmm0, rax
                    self.emit8(0xF2);
                    self.emit8(0x48);
                    self.emit8(0x0F);
                    self.emit8(0x2C);
                    self.emit8(0xC8); // cvttsd2si rcx, xmm0
                    self.emit8(0xF2);
                    self.emit8(0x48);
                    self.emit8(0x0F);
                    self.emit8(0x2A);
                    self.emit8(0xC9); // cvtsi2sd xmm1, rcx (trunc)
                    if (inst.op == .call_floor) {
                        self.emit8(0x66);
                        self.emit8(0x0F);
                        self.emit8(0x2E);
                        self.emit8(0xC8); // ucomisd xmm1, xmm0
                        const fl_ok = self.emitJccReloc(0x6, .code_offset, 0, fi); // jbe
                        self.emit8(0xF2);
                        self.emit8(0x0F);
                        self.emit8(0x5C);
                        self.emit8(0xCB); // subsd xmm1, xmm3
                        self.relocs[fl_ok].target_id = self.code_len;
                    } else {
                        self.emit8(0x66);
                        self.emit8(0x0F);
                        self.emit8(0x2E);
                        self.emit8(0xC1); // ucomisd xmm0, xmm1
                        const cl_ok = self.emitJccReloc(0x6, .code_offset, 0, fi); // jbe
                        self.emit8(0xF2);
                        self.emit8(0x0F);
                        self.emit8(0x58);
                        self.emit8(0xCB); // addsd xmm1, xmm3
                        self.relocs[cl_ok].target_id = self.code_len;
                    }
                    self.emit8(0x66);
                    self.emit8(0x48);
                    self.emit8(0x0F);
                    self.emit8(0x7E);
                    self.emit8(0xC8); // movq rax, xmm1
                } else {
                    // round half away from zero: |x| in rcx, sign bit in r10
                    self.emit8(0x49);
                    self.emit8(0x21);
                    self.emit8(0xC2); // and r10, rax
                    self.emit8(0x66);
                    self.emit8(0x48);
                    self.emit8(0x0F);
                    self.emit8(0x6E);
                    self.emit8(0xC1); // movq xmm0, rcx (|x|)
                    self.emit8(0xF2);
                    self.emit8(0x48);
                    self.emit8(0x0F);
                    self.emit8(0x2C);
                    self.emit8(0xC0); // cvttsd2si rax, xmm0
                    self.emit8(0xF2);
                    self.emit8(0x48);
                    self.emit8(0x0F);
                    self.emit8(0x2A);
                    self.emit8(0xC8); // cvtsi2sd xmm1, rax (trunc(|x|))
                    self.emit8(0xF2);
                    self.emit8(0x0F);
                    self.emit8(0x5C);
                    self.emit8(0xC1); // subsd xmm0, xmm1 (frac)
                    self.mov64imm(9, 0x3FE0_0000_0000_0000); // 0.5
                    self.emit8(0x66);
                    self.emit8(0x49);
                    self.emit8(0x0F);
                    self.emit8(0x6E);
                    self.emit8(0xD1); // movq xmm2, r9 (0.5)
                    self.emit8(0x66);
                    self.emit8(0x0F);
                    self.emit8(0x2E);
                    self.emit8(0xC2); // ucomisd xmm0, xmm2
                    const rnd_ok = self.emitJccReloc(0x2, .code_offset, 0, fi); // jb
                    self.emit8(0xF2);
                    self.emit8(0x0F);
                    self.emit8(0x58);
                    self.emit8(0xCB); // addsd xmm1, xmm3
                    self.relocs[rnd_ok].target_id = self.code_len;
                    self.emit8(0x66);
                    self.emit8(0x48);
                    self.emit8(0x0F);
                    self.emit8(0x7E);
                    self.emit8(0xC8); // movq rax, xmm1
                    self.emit8(0x4C);
                    self.emit8(0x09);
                    self.emit8(0xD0); // or rax, r10
                }
                const r_done_pos = self.code_len;
                self.relocs[r_done0].target_id = r_done_pos;
                self.relocs[r_done1].target_id = r_done_pos;
                if (inst.dest != 0) self.storeRegToVreg(0, inst.dest);
            },
            .call_sin => {
                self.loadVregToReg(inst.args[0], 7);
                self.emitCallReloc(.sin_fn, 0);
                if (inst.dest != 0) self.storeRegToVreg(0, inst.dest);
            },
            .call_cos => {
                self.loadVregToReg(inst.args[0], 7);
                self.emitCallReloc(.cos_fn, 0);
                if (inst.dest != 0) self.storeRegToVreg(0, inst.dest);
            },

            // ── Portable Bitwise Operations ──
            .call_popcount => {
                if (self.cpu_popcnt) {
                    // `popcnt r64, r/m64` takes any two registers, so the count
                    // can land straight in the register the allocator gave the
                    // result and read straight from the one holding the
                    // argument. The old form routed both through rax, which cost
                    // a move on each side of a single instruction:
                    //
                    //     mov %rsi,%rax ; popcnt %rax,%rax ; mov %rax,%r10
                    //     popcnt %rsi,%r10
                    //
                    // In 08_bitmix that is two of the hot loop's twenty-two
                    // instructions, twenty million times. The CPUID gate, the
                    // fail-closed guard in emitStartStub and the --cpu=baseline
                    // opt-out below are untouched: this only re-encodes the
                    // operands of an instruction that was already guarded.
                    const src_reg: u8 = self.vregPhys(inst.args[0]) orelse blk: {
                        self.loadVregToReg(inst.args[0], 0);
                        break :blk 0;
                    };
                    // No register of its own: count into rax, or into rcx when
                    // rax already holds the argument, and let the store below
                    // put the result where it belongs.
                    const dst_reg: u8 = self.vregPhys(inst.dest) orelse if (src_reg == 0) 1 else 0;
                    self.emit8(0xF3);
                    self.emitRex(dst_reg, src_reg);
                    self.emit8(0x0F);
                    self.emit8(0xB8);
                    self.emitModRM(3, dst_reg, src_reg);
                    if (inst.dest != 0 and self.vregPhys(inst.dest) == null) {
                        self.storeRegToVreg(dst_reg, inst.dest);
                    }
                } else {
                    // Baseline x86-64 SWAR popcount (does not require POPCNT CPUID)
                    self.loadVregToReg(inst.args[0], 0);
                    // popcnt rax, rax — F3 48 0F B8 C0. One instruction with
                    // 3-cycle latency replaces the 21-instruction SWAR sequence
                    // below, four of whose `movabs` operands are loop-invariant
                    // 64-bit masks re-materialised on every iteration because
                    // they are emitted here rather than existing as IR
                    // constants the allocator could keep in a register.
                    //
                    // On 08_bitmix the hot loop drops from 51 instructions to
                    // 30; clang -O3 -march=native emits popcnt for the same
                    // source and reaches 22, so this closes most of that gap.
                    //
                    // Gated on a host CPUID sample taken at compile time and
                    // paired with the fail-closed guard in emitStartStub, so the
                    // instruction can never appear in a binary that might meet a
                    // CPU without it. --cpu=baseline keeps the SWAR form for a
                    // portable artifact.
                    self.movRegReg(1, 0);
                    self.emit8(0x48);
                    self.emit8(0xD1);
                    self.emit8(0xE9); // shr rcx, 1
                    self.mov64imm(2, 0x5555_5555_5555_5555);
                    self.emit8(0x48);
                    self.emit8(0x21);
                    self.emit8(0xD1); // and rcx, rdx
                    self.emit8(0x48);
                    self.emit8(0x29);
                    self.emit8(0xC8); // sub rax, rcx
                    self.mov64imm(2, 0x3333_3333_3333_3333);
                    self.movRegReg(1, 0);
                    self.emit8(0x48);
                    self.emit8(0xC1);
                    self.emit8(0xE9);
                    self.emit8(2); // shr rcx, 2
                    self.emit8(0x48);
                    self.emit8(0x21);
                    self.emit8(0xD0); // and rax, rdx
                    self.emit8(0x48);
                    self.emit8(0x21);
                    self.emit8(0xD1); // and rcx, rdx
                    self.emit8(0x48);
                    self.emit8(0x01);
                    self.emit8(0xC8); // add rax, rcx
                    self.movRegReg(1, 0);
                    self.emit8(0x48);
                    self.emit8(0xC1);
                    self.emit8(0xE9);
                    self.emit8(4); // shr rcx, 4
                    self.emit8(0x48);
                    self.emit8(0x01);
                    self.emit8(0xC8); // add rax, rcx
                    self.mov64imm(2, 0x0F0F_0F0F_0F0F_0F0F);
                    self.emit8(0x48);
                    self.emit8(0x21);
                    self.emit8(0xD0); // and rax, rdx
                    self.mov64imm(2, 0x0101_0101_0101_0101);
                    self.emit8(0x48);
                    self.emit8(0x0F);
                    self.emit8(0xAF);
                    self.emit8(0xC2); // imul rax, rdx
                    self.emit8(0x48);
                    self.emit8(0xC1);
                    self.emit8(0xE8);
                    self.emit8(56); // shr rax, 56
                    if (inst.dest != 0) self.storeRegToVreg(0, inst.dest);
                }
            },
            .call_clz => {
                self.loadVregToReg(inst.args[0], 1);
                self.emit8(0x48);
                self.emit8(0x85);
                self.emit8(0xC9); // test rcx, rcx
                const clz_nz = self.emitJccReloc(0x5, .code_offset, 0, fi);
                self.mov64imm(0, 64);
                const clz_done = self.emitJmpReloc(.code_offset, 0, fi);
                self.relocs[clz_nz].target_id = self.code_len;
                self.emit8(0x48);
                self.emit8(0x0F);
                self.emit8(0xBD);
                self.emit8(0xC1); // bsr rax, rcx
                self.emit8(0x83);
                self.emit8(0xF0);
                self.emit8(63); // xor eax, 63
                self.relocs[clz_done].target_id = self.code_len;
                if (inst.dest != 0) self.storeRegToVreg(0, inst.dest);
            },
            .call_ctz => {
                self.loadVregToReg(inst.args[0], 1);
                self.emit8(0x48);
                self.emit8(0x85);
                self.emit8(0xC9); // test rcx, rcx
                const ctz_nz = self.emitJccReloc(0x5, .code_offset, 0, fi);
                self.mov64imm(0, 64);
                const ctz_done = self.emitJmpReloc(.code_offset, 0, fi);
                self.relocs[ctz_nz].target_id = self.code_len;
                self.emit8(0x48);
                self.emit8(0x0F);
                self.emit8(0xBC);
                self.emit8(0xC1); // bsf rax, rcx
                self.relocs[ctz_done].target_id = self.code_len;
                if (inst.dest != 0) self.storeRegToVreg(0, inst.dest);
            },
            .call_bswap => {
                self.loadVregToReg(inst.args[0], 0);
                self.emit8(0x48);
                self.emit8(0x0F);
                self.emit8(0xC8); // bswap rax
                if (inst.dest != 0) self.storeRegToVreg(0, inst.dest);
            },

            // ── Atomic Memory Operations ──
            .call_atomic_add => {
                self.emitRegArgsLoad(&inst.args, 2); // rdi = ptr, rsi = delta
                self.emitPtrTrap(7);
                self.movRegReg(0, 6);
                self.emit8(0xF0);
                self.emit8(0x48);
                self.emit8(0x0F);
                self.emit8(0xC1);
                self.emit8(0x07); // lock xadd [rdi], rax
                if (inst.dest != 0) self.storeRegToVreg(0, inst.dest);
            },
            .call_atomic_cas => {
                self.emitRegArgsLoad(&inst.args, 3); // rdi = ptr, rsi = expected, rdx = desired
                self.emitPtrTrap(7);
                self.movRegReg(0, 6);
                self.emit8(0xF0);
                self.emit8(0x48);
                self.emit8(0x0F);
                self.emit8(0xB1);
                self.emit8(0x17); // lock cmpxchg [rdi], rdx
                self.emit8(0x0F);
                self.emit8(0x94);
                self.emit8(0xC0); // sete al
                self.emit8(0x48);
                self.emit8(0x0F);
                self.emit8(0xB6);
                self.emit8(0xC0); // movzx rax, al
                if (inst.dest != 0) self.storeRegToVreg(0, inst.dest);
            },

            // ── Hash Maps ──
            .call_map_new => {
                if (inst.arg_count >= 1) {
                    self.loadVregToReg(inst.args[0], 7);
                } else {
                    self.xorReg(7, 7);
                }
                self.emitCallReloc(.map_new_fn, 0);
                if (inst.dest != 0) self.storeRegToVreg(0, inst.dest);
            },
            .call_map_set => {
                self.emitRegArgsLoad(&inst.args, 3);
                self.emitCallReloc(.map_set_fn, 0);
                if (inst.dest != 0) self.storeRegToVreg(0, inst.dest);
            },
            .call_map_get => {
                self.emitRegArgsLoad(&inst.args, 2);
                self.emitCallReloc(.map_get_fn, 0);
                if (inst.dest != 0) self.storeRegToVreg(0, inst.dest);
            },
            .call_map_has => {
                self.emitRegArgsLoad(&inst.args, 2);
                self.emitCallReloc(.map_has_fn, 0);
                if (inst.dest != 0) self.storeRegToVreg(0, inst.dest);
            },
            .call_map_del => {
                self.emitRegArgsLoad(&inst.args, 2);
                self.emitCallReloc(.map_del_fn, 0);
                if (inst.dest != 0) self.storeRegToVreg(0, inst.dest);
            },
            .call_map_len => {
                self.loadVregToReg(inst.args[0], 7);
                self.emitPtrTrap(7);
                self.emit8(0x48);
                self.emit8(0x8B);
                self.emit8(0x07); // mov rax, [rdi]
                if (inst.dest != 0) self.storeRegToVreg(0, inst.dest);
            },
            .call_map_free => {
                self.loadVregToReg(inst.args[0], 7);
                self.emit8(0x48);
                self.emit8(0x85);
                self.emit8(0xFF);
                const mf_skip = self.emitJccReloc(0x4, .code_offset, 0, fi);
                self.emitPtrTrap(7);
                self.pushReg(7);
                self.emit8(0x48);
                self.emit8(0x8B);
                self.emit8(0x7F);
                self.emit8(0x10); // rdi = [rdi+16] (entries_ptr)
                self.emitCallReloc(.free_fn, 0);
                self.popReg(7);
                self.emitCallReloc(.free_fn, 0);
                self.relocs[mf_skip].target_id = self.code_len;
                if (inst.dest != 0) {
                    self.xorReg(0, 0);
                    self.storeRegToVreg(0, inst.dest);
                }
            },

            // ── Channels ──
            .call_chan_new => {
                if (inst.arg_count >= 1) {
                    self.loadVregToReg(inst.args[0], 7);
                } else {
                    self.mov64imm(7, 16);
                }
                self.emitCallReloc(.chan_new_fn, 0);
                if (inst.dest != 0) self.storeRegToVreg(0, inst.dest);
            },
            .call_chan_send => {
                self.emitRegArgsLoad(&inst.args, 2);
                self.emitCallReloc(.chan_send_fn, 0);
                if (inst.dest != 0) self.storeRegToVreg(0, inst.dest);
            },
            .call_chan_recv => {
                self.loadVregToReg(inst.args[0], 7);
                self.emitCallReloc(.chan_recv_fn, 0);
                if (inst.dest != 0) self.storeRegToVreg(0, inst.dest);
            },
            .call_chan_close => {
                self.loadVregToReg(inst.args[0], 7);
                self.emitPtrTrap(7);
                // Acquire spinlock at [rdi], set [rdi+40] = 1, unlock
                const cc_spin = self.code_len;
                self.emit8(0xB8);
                self.emit32(1);
                self.emit8(0x87);
                self.emit8(0x07); // xchg [rdi], eax
                self.emit8(0x85);
                self.emit8(0xC0);
                const cc_got = self.emitJccReloc(0x4, .code_offset, 0, fi);
                self.emit8(0xF3);
                self.emit8(0x90);
                _ = self.emitJmpReloc(.code_offset, cc_spin, fi);
                self.relocs[cc_got].target_id = self.code_len;
                self.emit8(0x48);
                self.emit8(0xC7);
                self.emit8(0x47);
                self.emit8(40);
                self.emit32(1);
                self.emit8(0x48);
                self.emit8(0xC7);
                self.emit8(0x07);
                self.emit32(0);
                if (inst.dest != 0) {
                    self.xorReg(0, 0);
                    self.storeRegToVreg(0, inst.dest);
                }
            },

            // ── Assertions ──
            .call_assert => {
                self.loadVregToReg(inst.args[0], 0);
                self.emit8(0x48);
                self.emit8(0x85);
                self.emit8(0xC0);
                const as_ok = self.emitJccReloc(0x5, .code_offset, 0, fi);
                self.emitCallReloc(.assert_fail_fn, 0);
                self.relocs[as_ok].target_id = self.code_len;
                if (inst.dest != 0) {
                    self.xorReg(0, 0);
                    self.storeRegToVreg(0, inst.dest);
                }
            },
            .call_assert_eq => {
                self.loadVregToReg(inst.args[0], 0);
                self.loadVregToReg(inst.args[1], 1);
                self.emit8(0x48);
                self.emit8(0x39);
                self.emit8(0xC8); // cmp rax, rcx
                const ae_ok = self.emitJccReloc(0x4, .code_offset, 0, fi);
                self.emitCallReloc(.assert_fail_fn, 0);
                self.relocs[ae_ok].target_id = self.code_len;
                if (inst.dest != 0) {
                    self.xorReg(0, 0);
                    self.storeRegToVreg(0, inst.dest);
                }
            },

            // ── High-Security & Zero-Wrapper Systems Builtins ──
            .call_random_u64 => {
                self.subRspImm(16);
                self.movRegReg(7, 4); // rdi = rsp
                self.mov64imm(6, 8); // rsi = 8
                const ru_loop = self.code_len;
                self.xorReg(2, 2); // flags = 0
                self.mov64imm(0, 318); // SYS_getrandom
                self.syscallInst();
                self.emitCmpRegImm32(0, -4); // EINTR
                _ = self.emitJccReloc(0x4, .code_offset, ru_loop, fi);
                self.emit8(0x48);
                self.emit8(0x85);
                self.emit8(0xC0);
                const ru_ok = self.emitJccReloc(0xF, .code_offset, 0, fi); // jg
                self.emit8(0x0F);
                self.emit8(0x0B); // ud2 (never return unseeded zero on failure)
                self.relocs[ru_ok].target_id = self.code_len;
                self.emit8(0x48);
                self.emit8(0x01);
                self.emit8(0xC7); // add rdi, rax
                self.emit8(0x48);
                self.emit8(0x29);
                self.emit8(0xC6); // sub rsi, rax
                const ru_done = self.emitJccReloc(0x4, .code_offset, 0, fi); // jz
                _ = self.emitJmpReloc(.code_offset, ru_loop, fi);
                self.relocs[ru_done].target_id = self.code_len;
                self.emit8(0x48);
                self.emit8(0x8B);
                self.emit8(0x04);
                self.emit8(0x24); // mov rax, [rsp]
                self.emit8(0x48);
                self.emit8(0xC7);
                self.emit8(0x04);
                self.emit8(0x24);
                self.emit32(0); // mov qword [rsp], 0 (scrub CSPRNG stack slot)
                self.addRspImm(16);
                if (inst.dest != 0) self.storeRegToVreg(0, inst.dest);
            },
            .call_random_bytes => {
                self.emitRegArgsLoad(&inst.args, 2); // rdi = buf, rsi = len
                self.emit8(0x48);
                self.emit8(0x85);
                self.emit8(0xF6);
                const rb_nonneg = self.emitJccReloc(0x9, .code_offset, 0, fi); // jns
                self.emit8(0x0F);
                self.emit8(0x0B); // ud2
                self.relocs[rb_nonneg].target_id = self.code_len;
                self.pushReg(6); // original len
                self.emit8(0x48);
                self.emit8(0x85);
                self.emit8(0xF6);
                const rb_done0 = self.emitJccReloc(0x4, .code_offset, 0, fi);
                self.emitCheckPtrLenRegs(7, 6);
                const rb_loop = self.code_len;
                self.xorReg(2, 2);
                self.mov64imm(0, 318);
                self.syscallInst();
                self.emitCmpRegImm32(0, -4);
                _ = self.emitJccReloc(0x4, .code_offset, rb_loop, fi);
                self.emit8(0x48);
                self.emit8(0x85);
                self.emit8(0xC0);
                const rb_ok = self.emitJccReloc(0xF, .code_offset, 0, fi); // jg
                self.emit8(0x0F);
                self.emit8(0x0B); // ud2
                self.relocs[rb_ok].target_id = self.code_len;
                self.emit8(0x48);
                self.emit8(0x01);
                self.emit8(0xC7);
                self.emit8(0x48);
                self.emit8(0x29);
                self.emit8(0xC6);
                const rb_done = self.emitJccReloc(0x4, .code_offset, 0, fi);
                _ = self.emitJmpReloc(.code_offset, rb_loop, fi);
                const rb_end = self.code_len;
                self.relocs[rb_done0].target_id = rb_end;
                self.relocs[rb_done].target_id = rb_end;
                self.popReg(0);
                if (inst.dest != 0) self.storeRegToVreg(0, inst.dest);
            },
            // Runtime region registration. The helper is a plain C-ABI routine;
            // arguments go through the normal two-register path and the result
            // is the helper's return value.
            // @vnni_dot_u8_i8: exact i32-wrapping sum of (u8)x[i] * (i8)w[i].
            // rdi=x rsi=w rdx=n for the dispatched blob (AVX-512_VNNI when
            // the probe allows it, scalar otherwise). The IR contract traps on
            // n < 0; the span check below proves both n-byte inputs are live
            // memory before the kernel reads them unchecked. The blob returns
            // i32 in eax; sign-extend into the i64 vreg the IR promises.
            .call_vnni_dot => {
                self.loadVregToReg(inst.args[2], 1); // rcx = n
                self.emit8(0x48);
                self.emit8(0x85);
                self.emit8(0xC9); // test rcx, rcx
                const nonneg = self.emitJccReloc(0x9, .code_offset, 0, self.cur_fn_idx); // jns
                self.emit8(0x0F);
                self.emit8(0x0B); // ud2: negative length
                self.relocs[nonneg].target_id = self.code_len;
                self.loadVregToReg(inst.args[0], 0); // rax = x
                self.emitCheckPtrSpanCachedRegs(0, 1);
                self.loadVregToReg(inst.args[1], 0); // rax = w
                self.emitCheckPtrSpanCachedRegs(0, 1);
                self.emitRegArgsLoad(&inst.args, 3);
                self.emitCallReloc(.vnni_dot_fn, 0);
                self.emit8(0x48);
                self.emit8(0x63);
                self.emit8(0xC0); // movsxd rax, eax
                if (inst.dest != 0) self.storeRegToVreg(0, inst.dest);
            },
            // @wgmma is NVPTX-only: backend.emitBinary rejects such a module
            // before codegen. Keep a trap here so a future caller that forgets
            // the gate fails loudly instead of executing garbage.
            .call_wgmma_mma, .call_cluster_sync, .call_dsmem_map, .call_dsmem_store_f32, .call_dsmem_load_f32 => {
                self.emit8(0x0F);
                self.emit8(0x0B); // ud2
            },
            .gemm_f64 => {
                // Argument registers: rdi=a rsi=b rdx=c rcx=m r8=k r9=n, with
                // `flags` as the one stack argument (plus its 8-byte pad).
                //
                // The kernel validates flags, dimensions, overflow and
                // aliasing itself, but it cannot check that A, B and C are
                // *live memory*: the region directory is in this binary's
                // data page, not in the blob. So the three full byte spans are
                // verified here, once, before the kernel runs a single
                // unchecked load. __lir_chk_ptr_n proves the whole
                // [ptr, ptr+len) range lies inside one live chunk or region -
                // the slab path walks the bitmap for the containing chunk and
                // compares against its exact payload end - so this is a
                // span check, not a first-8-bytes check.
                // Each span check reloads its own operands from the vregs, so
                // no check can observe a register another one clobbered. Both
                // halves of each product are dimensions, never strides, so the
                // transposed forms need the same length.
                self.emitGemmSpanCheck(inst.args[0], inst.args[3], inst.args[4]); // A: m*k
                self.emitGemmSpanCheck(inst.args[1], inst.args[4], inst.args[5]); // B: k*n
                self.emitGemmSpanCheck(inst.args[2], inst.args[3], inst.args[5]); // C: m*n

                self.subRspImm(8);
                self.loadVregToReg(inst.args[6], 0);
                self.pushReg(0);
                self.emitRegArgsLoad(&inst.args, 6);
                self.emitCallReloc(.gemm_f64_fn, 0);
                self.addRspImm(16);
                if (inst.dest != 0) self.storeRegToVreg(0, inst.dest);
            },
            // @ce_head_f64: fused cross-entropy head. Same shape as @gemm_f64
            // (validation first, then a 7-argument SysV call through the
            // dispatched blob) but the dimensions come packed in `meta` rather
            // than as separate operands, and the result is f64 bits in rax.
            //
            // The kernel validates meta, dimensions and aliasing itself; the
            // emitter additionally proves the five byte spans are live memory
            // via __lir_chk_ptr_n before any unchecked kernel load or store.
            .ce_head_f64 => {
                self.emitCeHeadValidation(&inst.args);
                self.subRspImm(8);
                self.loadVregToReg(inst.args[6], 0);
                self.pushReg(0);
                self.emitRegArgsLoad(&inst.args, 6);
                self.emitCallReloc(.ce_head_f64_fn, 0);
                self.addRspImm(16);
                // The kernel returns the f64 in xmm0 (SysV); the IR carries
                // f64 as bits in a GPR, so move it across before storing.
                self.emit8(0x66);
                self.emit8(0x48);
                self.emit8(0x0F);
                self.emit8(0x7E);
                self.emit8(0xC0); // movq rax, xmm0
                if (inst.dest != 0) self.storeRegToVreg(0, inst.dest);
            },
            // @swiglu_fwd_f64 / @swiglu_bwd_f64 / @dwconv1d_* / @win_attn_*:
            // the same shape as @ce_head_f64 - validate and span-check every
            // touched buffer here, then call the dispatched kernel blob. All six
            // return i64 0 (the observable effect is the written outputs and the
            // trap on an invalid call), so there is no return value to move.
            .swiglu_fwd_f64 => {
                self.emitSwigluFwdValidation(&inst.args);
                self.emitRegArgsLoad(&inst.args, 4);
                self.emitCallReloc(.swiglu_fwd_fn, 0);
                if (inst.dest != 0) self.storeRegToVreg(0, inst.dest);
            },
            .swiglu_bwd_f64 => {
                self.emitSwigluBwdValidation(&inst.args);
                self.emitRegArgsLoad(&inst.args, 6);
                self.emitCallReloc(.swiglu_bwd_fn, 0);
                if (inst.dest != 0) self.storeRegToVreg(0, inst.dest);
            },
            .dwconv1d_fwd_f64 => {
                self.emitDwconv1dFwdValidation(&inst.args);
                self.emitRegArgsLoad(&inst.args, 6);
                self.emitCallReloc(.dwconv1d_fwd_fn, 0);
                if (inst.dest != 0) self.storeRegToVreg(0, inst.dest);
            },
            .dwconv1d_bwd_f64 => {
                self.emitDwconv1dBwdValidation(&inst.args);
                self.subRspImm(8);
                self.loadVregToReg(inst.args[6], 0);
                self.pushReg(0);
                self.emitRegArgsLoad(&inst.args, 6);
                self.emitCallReloc(.dwconv1d_bwd_fn, 0);
                self.addRspImm(16);
                if (inst.dest != 0) self.storeRegToVreg(0, inst.dest);
            },
            .win_attn_fwd_f64 => {
                self.emitWinAttnFwdValidation(&inst.args);
                self.emitRegArgsLoad(&inst.args, 6);
                self.emitCallReloc(.win_attn_fwd_fn, 0);
                if (inst.dest != 0) self.storeRegToVreg(0, inst.dest);
            },
            .win_attn_bwd_f64 => {
                self.emitWinAttnBwdValidation(&inst.args);
                self.emitRegArgsLoad(&inst.args, 3);
                self.emitCallReloc(.win_attn_bwd_fn, 0);
                if (inst.dest != 0) self.storeRegToVreg(0, inst.dest);
            },
            .register_region, .unregister_region => {
                self.emitRegArgsLoad(&inst.args, 2); // rdi = ptr, rsi = len
                self.emitCallReloc(if (inst.op == .register_region) .register_region_fn else .unregister_region_fn, 0);
                if (inst.dest != 0) {
                    if (self.vregPhys(inst.dest)) |dr| {
                        self.movRegReg(dr, 0);
                    } else {
                        self.storeRegToVreg(0, inst.dest);
                    }
                }
            },
            .call_secure_zero => {
                self.emitRegArgsLoad(&inst.args, 2); // rdi = ptr, rsi = len
                self.emit8(0x48);
                self.emit8(0x85);
                self.emit8(0xF6);
                const sz_nonneg = self.emitJccReloc(0x9, .code_offset, 0, fi);
                self.emit8(0x0F);
                self.emit8(0x0B);
                self.relocs[sz_nonneg].target_id = self.code_len;
                self.emit8(0x48);
                self.emit8(0x85);
                self.emit8(0xF6);
                const sz_done = self.emitJccReloc(0x4, .code_offset, 0, fi);
                self.emitCheckPtrLenRegs(7, 6);
                self.movRegReg(1, 6);
                self.xorReg(0, 0);
                self.emit8(0xFC); // cld
                self.emit8(0xF3);
                self.emit8(0xAA); // rep stosb
                self.relocs[sz_done].target_id = self.code_len;
                if (inst.dest != 0) {
                    self.xorReg(0, 0);
                    self.storeRegToVreg(0, inst.dest);
                }
            },
            .call_const_time_eq => {
                self.emitRegArgsLoad(&inst.args, 3); // rdi = a, rsi = b, rdx = len
                self.emit8(0x48);
                self.emit8(0x85);
                self.emit8(0xD2);
                const ct_nonneg = self.emitJccReloc(0x9, .code_offset, 0, fi);
                self.emit8(0x0F);
                self.emit8(0x0B);
                self.relocs[ct_nonneg].target_id = self.code_len;
                self.emit8(0x48);
                self.emit8(0x85);
                self.emit8(0xD2);
                const ct_zero_len = self.emitJccReloc(0x4, .code_offset, 0, fi);
                self.emitCheckPtrLenRegs(7, 2);
                self.emitCheckPtrLenRegs(6, 2);
                self.xorReg(8, 8);
                self.xorReg(1, 1);
                const ct_loop = self.code_len;
                self.emit8(0x0F);
                self.emit8(0xB6);
                self.emit8(0x04);
                self.emit8(0x0F); // movzx eax, byte ptr [rdi+rcx]
                self.emit8(0x32);
                self.emit8(0x04);
                self.emit8(0x0E); // xor al, byte ptr [rsi+rcx]
                self.emit8(0x41);
                self.emit8(0x08);
                self.emit8(0xC0); // or r8b, al
                self.emit8(0x48);
                self.emit8(0xFF);
                self.emit8(0xC1); // inc rcx
                self.emit8(0x48);
                self.emit8(0x39);
                self.emit8(0xD1); // cmp rcx, rdx
                _ = self.emitJccReloc(0x2, .code_offset, ct_loop, fi); // jb
                self.emit8(0x45);
                self.emit8(0x84);
                self.emit8(0xC0); // test r8b, r8b
                self.emit8(0x0F);
                self.emit8(0x94);
                self.emit8(0xC0); // sete al
                self.emit8(0x48);
                self.emit8(0x0F);
                self.emit8(0xB6);
                self.emit8(0xC0); // movzx rax, al
                const ct_done = self.emitJmpReloc(.code_offset, 0, fi);
                self.relocs[ct_zero_len].target_id = self.code_len;
                self.mov64imm(0, 1);
                self.relocs[ct_done].target_id = self.code_len;
                if (inst.dest != 0) self.storeRegToVreg(0, inst.dest);
            },
            .call_checked_add, .call_checked_sub, .call_checked_mul => {
                self.loadVregToReg(inst.args[0], 0);
                self.loadVregToReg(inst.args[1], 1);
                if (inst.op == .call_checked_add) {
                    self.emit8(0x48);
                    self.emit8(0x01);
                    self.emit8(0xC8); // add rax, rcx
                } else if (inst.op == .call_checked_sub) {
                    self.emit8(0x48);
                    self.emit8(0x29);
                    self.emit8(0xC8); // sub rax, rcx
                } else {
                    self.emit8(0x48);
                    self.emit8(0x0F);
                    self.emit8(0xAF);
                    self.emit8(0xC1); // imul rax, rcx
                }
                self.emit8(0x71);
                self.emit8(0x02); // jno +2
                self.emit8(0x0F);
                self.emit8(0x0B); // ud2
                if (inst.dest != 0) self.storeRegToVreg(0, inst.dest);
            },
            .call_getenv => {
                self.loadVregToReg(inst.args[0], 7); // rdi = name_str
                self.emitPtrTrap(7);
                self.emit8(0x4C);
                self.emit8(0x8B);
                self.emit8(0x47);
                self.emit8(0xF8); // r8 = [rdi - 8] (name_len)
                self.mov64imm(0, DATA_VADDR);
                self.emit8(0x4C);
                self.emit8(0x8B);
                self.emit8(0x48);
                self.emit8(0x68); // r9 = [DATA_VADDR + 0x68] (envp)
                self.emit8(0x4D);
                self.emit8(0x85);
                self.emit8(0xC9);
                const ge_not_found_null = self.emitJccReloc(0x4, .code_offset, 0, fi);
                const ge_env_loop = self.code_len;
                self.emit8(0x4D);
                self.emit8(0x8B);
                self.emit8(0x11); // r10 = [r9]
                self.emit8(0x4D);
                self.emit8(0x85);
                self.emit8(0xD2);
                const ge_not_found_end = self.emitJccReloc(0x4, .code_offset, 0, fi);
                self.xorReg(1, 1);
                const ge_cmp_loop = self.code_len;
                self.emit8(0x4C);
                self.emit8(0x39);
                self.emit8(0xC1); // cmp rcx, r8
                const ge_cmp_eq_sign = self.emitJccReloc(0x4, .code_offset, 0, fi);
                self.emit8(0x41);
                self.emit8(0x0F);
                self.emit8(0xB6);
                self.emit8(0x04);
                self.emit8(0x0A); // movzx eax, byte ptr [r10+rcx]
                self.emit8(0x84);
                self.emit8(0xC0); // test al, al
                const ge_next1 = self.emitJccReloc(0x4, .code_offset, 0, fi);
                self.emit8(0x3A);
                self.emit8(0x04);
                self.emit8(0x0F); // cmp al, byte ptr [rdi+rcx]
                const ge_next2 = self.emitJccReloc(0x5, .code_offset, 0, fi);
                self.emit8(0x48);
                self.emit8(0xFF);
                self.emit8(0xC1); // inc rcx
                _ = self.emitJmpReloc(.code_offset, ge_cmp_loop, fi);
                self.relocs[ge_cmp_eq_sign].target_id = self.code_len;
                self.emit8(0x43);
                self.emit8(0x80);
                self.emit8(0x3C);
                self.emit8(0x02);
                self.emit8('='); // cmp byte ptr [r10+r8], '='
                const ge_next3 = self.emitJccReloc(0x5, .code_offset, 0, fi);
                // Found! rsi = r10 + r8 + 1
                self.emit8(0x4B);
                self.emit8(0x8D);
                self.emit8(0x74);
                self.emit8(0x02);
                self.emit8(1); // lea rsi, [r10 + r8 + 1]
                self.xorReg(1, 1);
                const ge_len_loop = self.code_len;
                self.emit8(0x80);
                self.emit8(0x3C);
                self.emit8(0x0E);
                self.emit8(0x00); // cmp byte ptr [rsi+rcx], 0
                const ge_len_done = self.emitJccReloc(0x4, .code_offset, 0, fi);
                self.emit8(0x48);
                self.emit8(0xFF);
                self.emit8(0xC1);
                _ = self.emitJmpReloc(.code_offset, ge_len_loop, fi);
                self.relocs[ge_len_done].target_id = self.code_len;
                self.pushReg(6);
                self.pushReg(1);
                self.emitLeaRegDisp(7, 1, 9);
                self.emitCallReloc(.malloc_fn, 0);
                self.emitTestRegZeroTrap(0);
                self.popReg(1);
                self.popReg(6);
                self.emit8(0x48);
                self.emit8(0x89);
                self.emit8(0x08); // [rax] = val_len
                self.emitLeaRegDisp(7, 0, 8);
                self.pushReg(7);
                self.emitByteCopy();
                self.emit8(0xC6);
                self.emit8(0x07);
                self.emit8(0x00);
                self.popReg(0);
                const ge_done = self.emitJmpReloc(.code_offset, 0, fi);
                const ge_next_pos = self.code_len;
                self.relocs[ge_next1].target_id = ge_next_pos;
                self.relocs[ge_next2].target_id = ge_next_pos;
                self.relocs[ge_next3].target_id = ge_next_pos;
                self.emit8(0x49);
                self.emit8(0x83);
                self.emit8(0xC1);
                self.emit8(0x08); // add r9, 8
                _ = self.emitJmpReloc(.code_offset, ge_env_loop, fi);
                const ge_nf_pos = self.code_len;
                self.relocs[ge_not_found_null].target_id = ge_nf_pos;
                self.relocs[ge_not_found_end].target_id = ge_nf_pos;
                const empty_idx = self.addString("");
                self.leaRipRodata(0, empty_idx);
                self.relocs[ge_done].target_id = self.code_len;
                if (inst.dest != 0) self.storeRegToVreg(0, inst.dest);
            },
            .call_sleep_ms => {
                self.loadVregToReg(inst.args[0], 0);
                self.emit8(0x48);
                self.emit8(0x85);
                self.emit8(0xC0);
                const sl_zero = self.emitJccReloc(0xE, .code_offset, 0, fi); // jle
                self.emit8(0x48);
                self.emit8(0x99); // cqo
                self.mov64imm(1, 1000);
                self.emit8(0x48);
                self.emit8(0xF7);
                self.emit8(0xF9); // idiv rcx -> rax=sec, rdx=rem_ms
                self.emit8(0x48);
                self.emit8(0x69);
                self.emit8(0xD2);
                self.emit32(1000000); // imul rdx, rdx, 1_000_000
                self.pushReg(2); // tv_nsec
                self.pushReg(0); // tv_sec
                const sl_retry = self.code_len;
                self.movRegReg(7, 4);
                self.movRegReg(6, 4);
                self.mov64imm(0, 35); // SYS_nanosleep
                self.syscallInst();
                self.emitCmpRegImm32(0, -4); // EINTR
                _ = self.emitJccReloc(0x4, .code_offset, sl_retry, fi);
                self.addRspImm(16);
                const sl_done = self.emitJmpReloc(.code_offset, 0, fi);
                self.relocs[sl_zero].target_id = self.code_len;
                self.xorReg(0, 0);
                self.relocs[sl_done].target_id = self.code_len;
                if (inst.dest != 0) self.storeRegToVreg(0, inst.dest);
            },
            .call_read_u32 => {
                const ptr_reg: u8 = self.vregPhys(inst.args[0]) orelse blk: {
                    self.loadVregToReg(inst.args[0], 0);
                    break :blk 0;
                };
                if (!inst.unchecked_access) self.emitPtrTrapN(ptr_reg, 4);
                const dst_reg: u8 = self.vregPhys(inst.dest) orelse 0;
                self.emitMemLoadU32(dst_reg, ptr_reg);
                if (inst.dest != 0 and self.vregPhys(inst.dest) == null) self.storeRegToVreg(dst_reg, inst.dest);
            },
            .call_write_u32 => {
                const ptr_reg: u8 = self.vregPhys(inst.args[0]) orelse blk: {
                    self.loadVregToReg(inst.args[0], 0);
                    break :blk 0;
                };
                if (!inst.unchecked_access) self.emitPtrTrapN(ptr_reg, 4);
                const val_reg: u8 = self.vregPhys(inst.args[1]) orelse blk_v: {
                    self.loadVregToReg(inst.args[1], 1);
                    break :blk_v 1;
                };
                self.emitMemStoreU32(ptr_reg, val_reg);
                if (inst.dest != 0) {
                    if (self.vregPhys(inst.dest)) |dr| {
                        self.xorReg(dr, dr);
                    } else {
                        self.xorReg(0, 0);
                        self.storeRegToVreg(0, inst.dest);
                    }
                }
            },
            .call_read_u64 => {
                if (!self.emitFoldedMemAccess(inst, false)) {
                    const ptr_reg: u8 = self.vregPhys(inst.args[0]) orelse blk: {
                        self.loadVregToReg(inst.args[0], 0);
                        break :blk 0;
                    };
                    // hoistBoundsChecks proved this buffer is entirely inside the
                    // heap for the whole loop, so the per-access check is redundant.
                    if (!inst.unchecked_access) self.emitPtrTrapN(ptr_reg, 8);
                    const dst_reg: u8 = self.vregPhys(inst.dest) orelse 0;
                    self.emitMemLoadDisp(dst_reg, ptr_reg, 0);
                    if (inst.dest != 0 and self.vregPhys(inst.dest) == null) self.storeRegToVreg(dst_reg, inst.dest);
                }
            },
            .call_write_u64 => {
                if (!self.emitFoldedMemAccess(inst, true)) {
                    const ptr_reg: u8 = self.vregPhys(inst.args[0]) orelse blk: {
                        self.loadVregToReg(inst.args[0], 0);
                        break :blk 0;
                    };
                    if (!inst.unchecked_access) self.emitPtrTrapN(ptr_reg, 8);
                    const val_reg: u8 = self.vregPhys(inst.args[1]) orelse blk_v: {
                        self.loadVregToReg(inst.args[1], 1);
                        break :blk_v 1;
                    };
                    self.emitMemStoreDisp(ptr_reg, val_reg, 0);
                    if (inst.dest != 0) {
                        if (self.vregPhys(inst.dest)) |dr| {
                            self.xorReg(dr, dr);
                        } else {
                            self.xorReg(0, 0);
                            self.storeRegToVreg(0, inst.dest);
                        }
                    }
                }
            },

            .bounds_hoist_guard => {
                // Sound span guard (Issue #2 Option A; see the BOUNDS-HOIST
                // section of kor/opt.zig). The hoisting pass proved that every
                // access of the loop this guard protects lies inside
                // [start, start+len), so one call into the chunk verifier
                // replaces all of their probes:
                //
                //   __lir_chk_ptr_n(start, len)
                //
                // It accepts exactly what a per-access check accepts — the
                // whole range inside one live chunk, or the pointer entirely
                // outside the managed heap — and traps otherwise, so an
                // out-of-bounds loop still traps; it just traps once, before
                // the first access, instead of at the access. The helper takes
                // both operands on the stack and preserves every GPR, and
                // rax/rcx are scratch here: the register allocator never
                // assigns a vreg to them. `arg_count == 2` means the length is
                // a runtime vreg (a loop bound the compiler could not fold);
                // otherwise `imm` carries it.
                self.loadVregToReg(inst.args[0], 0);
                if (inst.arg_count >= 2) {
                    self.loadVregToReg(inst.args[1], 1);
                } else {
                    self.mov64imm(1, @bitCast(inst.imm));
                }
                self.emitCheckPtrLenRegs(0, 1);
            },

            .nop, .struct_decl, .module_import => {},
            else => {},
        }
    }

    /// Emit common constant multiplies without a general IMUL where a single
    /// shift, LEA, move, or negate does the same work. The LEA forms cover
    /// 2x/3x/5x/9x; in-place powers of two are safe only when the allocator has
    /// coalesced the result with its dying source. Other constants retain the
    /// one-instruction IMUL immediate path.
    fn emitMulImmediateFast(self: *IRCodegen, dst: u8, src: u8, imm: i32) bool {
        if (imm == 2) {
            self.emitLeaRegIdxScale(dst, src, src, 0);
            return true;
        }
        if (imm == 3) {
            self.emitLeaRegIdxScale(dst, src, src, 1);
            return true;
        }
        if (imm == 5) {
            self.emitLeaRegIdxScale(dst, src, src, 2);
            return true;
        }
        if (imm == 9) {
            self.emitLeaRegIdxScale(dst, src, src, 3);
            return true;
        }
        if (imm == 0) {
            self.xorReg(dst, dst);
            return true;
        }
        if (imm == 1) {
            self.movRegReg(dst, src);
            return true;
        }
        if (imm == -1 and dst == src) {
            self.emitNegReg(dst);
            return true;
        }
        if (dst == src and imm > 0 and (@as(u32, @intCast(imm)) & (@as(u32, @intCast(imm)) - 1)) == 0) {
            const shift: u8 = @intCast(@ctz(@as(u32, @intCast(imm))));
            if (shift == 0) return true;
            self.emit8(if (dst >= 8) 0x49 else 0x48);
            self.emit8(0xC1);
            self.emit8(0xE0 | (dst & 7)); // shl r/m64, imm8
            self.emit8(shift);
            return true;
        }
        return false;
    }

    fn compileRegBinOp(self: *IRCodegen, inst: IRInst) void {
        const op = inst.op;
        var s1 = inst.src1;
        var s2 = inst.src2;

        // Put i32 constant on RHS if commutative and LHS is constant
        if (isCommutative(op) and s1 > 0 and s1 < MAX_VREGS and self.vreg_const_known[s1] and
            fitsI32NonMin(self.vreg_const_imm[s1]) and
            !(s2 > 0 and s2 < MAX_VREGS and self.vreg_const_known[s2]))
        {
            const tmp = s1;
            s1 = s2;
            s2 = tmp;
        }

        const rd_opt = self.vregPhys(inst.dest);
        const r1_opt = self.vregPhys(s1);

        // Immediate RHS fast path!
        if (s2 > 0 and s2 < MAX_VREGS and self.vreg_const_known[s2] and fitsI32NonMin(self.vreg_const_imm[s2])) {
            const imm: i32 = @intCast(self.vreg_const_imm[s2]);
            if ((op == .add or op == .sub) and rd_opt != null and r1_opt != null and rd_opt.? != r1_opt.?) {
                const disp: i32 = if (op == .add) imm else -imm;
                self.emitLeaRegDisp(rd_opt.?, r1_opt.?, disp);
                return;
            }
            if (op == .mul and rd_opt != null) {
                const rd = rd_opt.?;
                const rs = r1_opt orelse blk: {
                    self.loadVregToReg(s1, 0);
                    break :blk 0;
                };
                if (self.emitMulImmediateFast(rd, rs, imm)) return;
                self.emitRex(rd, rs);
                if (imm >= -128 and imm <= 127) {
                    self.emit8(0x6B);
                    self.emitModRM(3, rd, rs);
                    self.emit8(@bitCast(@as(i8, @intCast(imm))));
                } else {
                    self.emit8(0x69);
                    self.emitModRM(3, rd, rs);
                    self.emit32(@bitCast(imm));
                }
                return;
            }
            const dst_reg: u8 = rd_opt orelse 0;
            self.loadVregToReg(s1, dst_reg);
            if (op == .mul) {
                if (!self.emitMulImmediateFast(dst_reg, dst_reg, imm)) {
                    self.emitRex(dst_reg, dst_reg);
                    if (imm >= -128 and imm <= 127) {
                        self.emit8(0x6B);
                        self.emitModRM(3, dst_reg, dst_reg);
                        self.emit8(@bitCast(@as(i8, @intCast(imm))));
                    } else {
                        self.emit8(0x69);
                        self.emitModRM(3, dst_reg, dst_reg);
                        self.emit32(@bitCast(imm));
                    }
                }
            } else {
                const subop: u8 = switch (op) {
                    .add => 0,
                    .bit_or => 1,
                    .bit_and => 4,
                    .sub => 5,
                    .bit_xor => 6,
                    else => 0,
                };
                self.emitAluRegImm32(subop, dst_reg, imm);
            }
            if (rd_opt == null) self.storeRegToVreg(dst_reg, inst.dest);
            return;
        }

        const r2_opt = self.vregPhys(s2);
        if (rd_opt != null) {
            const rd = rd_opt.?;
            if (r1_opt != null and r2_opt != null) {
                const r1 = r1_opt.?;
                const r2 = r2_opt.?;
                if (op == .add and rd != r1 and rd != r2 and r2 != 4) {
                    self.emitLeaRegIdxScale(rd, r1, r2, 0);
                    return;
                }
                if (rd != r2) {
                    self.movRegReg(rd, r1);
                    self.emitBinRegReg(op, rd, r2);
                    return;
                } else if (isCommutative(op)) {
                    self.emitBinRegReg(op, rd, r1);
                    return;
                }
            }
            const scratch: u8 = if (rd == 11) 10 else 11;
            if (r1_opt != null and r1_opt.? == rd) {
                self.loadVregToReg(s2, scratch);
                self.emitBinRegReg(op, rd, scratch);
                return;
            } else if (isCommutative(op) and r2_opt != null and r2_opt.? == rd) {
                self.loadVregToReg(s1, scratch);
                self.emitBinRegReg(op, rd, scratch);
                return;
            } else if (r2_opt != null and r2_opt.? == rd) {
                self.loadVregToReg(s1, scratch);
                self.emitBinRegReg(op, scratch, rd);
                self.movRegReg(rd, scratch);
                return;
            } else {
                self.loadVregToReg(s1, rd);
                // The right operand is the source of the machine instruction, so
                // a register it already has is the register to encode - copying
                // it to a scratch first is a `mov` that computes nothing. This
                // branch is reached when the *left* operand has no register (it
                // was spilled, or it is a wide literal being materialised), and
                // the two cases above only fire when both do.
                if (r2_opt != null and r2_opt.? != rd) {
                    self.emitBinRegReg(op, rd, r2_opt.?);
                } else {
                    self.loadVregToReg(s2, scratch);
                    self.emitBinRegReg(op, rd, scratch);
                }
                return;
            }
        }

        self.loadVregToReg(s1, 0);
        self.loadVregToReg(s2, 1);
        self.emitBinRegReg(op, 0, 1);
        self.storeRegToVreg(0, inst.dest);
    }

    fn emitBinRegReg(self: *IRCodegen, op: IROp, dst: u8, src: u8) void {
        if (op == .mul) {
            self.emitRex(dst, src);
            self.emit8(0x0F);
            self.emit8(0xAF);
            self.emitModRM(3, dst, src);
            return;
        }
        const opcode: u8 = switch (op) {
            .add => 0x01,
            .sub => 0x29,
            .bit_and => 0x21,
            .bit_or => 0x09,
            .bit_xor => 0x31,
            else => return,
        };
        self.emitRex(src, dst);
        self.emit8(opcode);
        self.emitModRM(3, src, dst);
    }

    fn emitMemLoadDisp(self: *IRCodegen, dst: u8, base: u8, disp: i32) void {
        self.emitRex(dst, base);
        self.emit8(0x8B);
        if (disp == 0 and (base & 7) != 5 and (base & 7) != 4) {
            self.emitModRM(0, dst, base);
        } else if (disp >= -128 and disp <= 127) {
            self.emitModRM(1, dst, base);
            if ((base & 7) == 4) self.emit8(0x24);
            self.emit8(@intCast(disp & 0xFF));
        } else {
            self.emitModRM(2, dst, base);
            if ((base & 7) == 4) self.emit8(0x24);
            self.emit32(@bitCast(disp));
        }
    }

    fn emitMemStoreDisp(self: *IRCodegen, base: u8, src: u8, disp: i32) void {
        self.emitRex(src, base);
        self.emit8(0x89);
        if (disp == 0 and (base & 7) != 5 and (base & 7) != 4) {
            self.emitModRM(0, src, base);
        } else if (disp >= -128 and disp <= 127) {
            self.emitModRM(1, src, base);
            if ((base & 7) == 4) self.emit8(0x24);
            self.emit8(@intCast(disp & 0xFF));
        } else {
            self.emitModRM(2, src, base);
            if ((base & 7) == 4) self.emit8(0x24);
            self.emit32(@bitCast(disp));
        }
    }

    /// movq m64, xmm<src> — 66 REX.W 0F 7E /r with a memory operand. Stores the
    /// low 64 bits of an SSE register straight to memory, the single instruction
    /// that replaces the GPR round trip (movq xmm->gpr; mov gpr->mem) when an f64
    /// value is cached in SSE and its last use is this store. Mirrors
    /// emitMemStoreDisp's displacement/SIB handling; the opcode is MOVQ with the
    /// xmm as the source (reg field) and the memory as the destination (rm).
    fn emitMemStoreXmmDisp(self: *IRCodegen, xmm_src: u8, base: u8, disp: i32) void {
        self.emit8(0x66);
        self.emitRexSse(true, xmm_src, base);
        self.emit8(0x0F);
        self.emit8(0x7E);
        if (disp == 0 and (base & 7) != 5 and (base & 7) != 4) {
            self.emitModRM(0, xmm_src, base);
        } else if (disp >= -128 and disp <= 127) {
            self.emitModRM(1, xmm_src, base);
            if ((base & 7) == 4) self.emit8(0x24);
            self.emit8(@intCast(disp & 0xFF));
        } else {
            self.emitModRM(2, xmm_src, base);
            if ((base & 7) == 4) self.emit8(0x24);
            self.emit32(@bitCast(disp));
        }
    }

    /// movq m64, xmm<src> with a base+index*scale+disp address — the indexed
    /// counterpart of emitMemStoreXmmDisp. Mirrors emitMemStoreIdxScaleDisp; the
    /// SIB byte (second operand byte) carries the index/scale/base.
    fn emitMemStoreXmmIdxScaleDisp(self: *IRCodegen, xmm_src: u8, base: u8, idx: u8, scale_log2: u2, disp: i32) void {
        std.debug.assert(idx != 4);
        var rex: u8 = 0x48;
        if (xmm_src >= 8) rex |= 0x04;
        if (idx >= 8) rex |= 0x02;
        if (base >= 8) rex |= 0x01;
        self.emit8(0x66);
        self.emit8(rex);
        self.emit8(0x0F);
        self.emit8(0x7E);
        if (disp == 0 and (base & 7) != 5) {
            self.emit8(0x04 | ((xmm_src & 7) << 3));
            self.emit8((@as(u8, scale_log2) << 6) | ((idx & 7) << 3) | (base & 7));
        } else if (disp >= -128 and disp <= 127) {
            self.emit8(0x44 | ((xmm_src & 7) << 3));
            self.emit8((@as(u8, scale_log2) << 6) | ((idx & 7) << 3) | (base & 7));
            self.emit8(@bitCast(@as(i8, @intCast(disp))));
        } else {
            self.emit8(0x84 | ((xmm_src & 7) << 3));
            self.emit8((@as(u8, scale_log2) << 6) | ((idx & 7) << 3) | (base & 7));
            self.emit32(@bitCast(disp));
        }
    }

    fn emitTestRegZeroTrap(self: *IRCodegen, reg: u8) void {
        self.emitRex(reg, reg);
        self.emit8(0x85);
        self.emitModRM(3, reg, reg); // test reg, reg
        self.emit8(0x75);
        self.emit8(0x02); // jnz +2
        self.emit8(0x0F);
        self.emit8(0x0B); // ud2
    }

    fn emitBasicPtrTrap(self: *IRCodegen, reg: u8) void {
        self.emitCmpRegImm32(reg, 4096);
        self.emit8(0x73);
        self.emit8(0x02); // jae +2 (unsigned >= 4096: reject NULL and 1..4095)
        self.emit8(0x0F);
        self.emit8(0x0B); // ud2
        self.emitRex(reg, reg);
        self.emit8(0x85);
        self.emitModRM(3, reg, reg); // test reg, reg
        self.emit8(0x79);
        self.emit8(0x02); // jns +2 (bit 63 == 0: reject negative error ints & kernel addresses)
        self.emit8(0x0F);
        self.emit8(0x0B); // ud2
    }

    /// Pointer check for the hottest access opcodes: the hot path stays inline,
    /// the cold half is parked after the function's last block.
    ///
    /// SECURITY: the heap-range screen and the __lir_chk_heap{1,4,8} verifier
    /// call below are load-bearing runtime bounds checks for every hot memory
    /// access. There used to be an environment-variable switch here
    /// (LIR_TRAP_CEIL) that compiled them away for "measurement-only" builds.
    /// It was removed on purpose: an env var that silently strips memory
    /// safety from produced binaries leaves no trace in the artifact and is
    /// indistinguishable from an attack. Nothing in this file may downgrade
    /// the emitted checks based on ambient configuration; if a future change
    /// needs an unsafe fast path it must be an explicit opt-in CLI flag that
    /// (a) refuses ReleaseSafe-like modes, (b) prints a loud warning, and
    /// (c) embeds a permanent marker in the output binary.
    fn emitPtrTrapN(self: *IRCodegen, reg: u8, access_bytes: u8) void {
        std.debug.assert(reg != 4);
        if (self.deferred_ptr_cold_count >= self.deferred_ptr_cold.len) {
            // A full table used to mean degrading to the inline trampoline, and
            // that trampoline calls the verifier between two instructions of the
            // program. The call empties the SSE cache, and emptying is only sound
            // for values whose home is current - a private FP result has no home
            // store at all, so the next read of it computed with a number nobody
            // had ever written. Flushing the table keeps the call out of the
            // stream entirely, which is both correct and what the hot path wants.
            self.flushDeferredPtrColdInline();
        }
        if (self.deferred_ptr_cold_count >= self.deferred_ptr_cold.len) {
            // Unreachable unless the table cannot be drained.
            self.emitPtrTrapNInline(reg, access_bytes);
            return;
        }

        // Two compares and two forward branches that point *directly* at the
        // deferred cold body, so the access itself falls through with no third
        // branch and no inline trampoline at all. (A trampoline would sit
        // exactly in the fall-through path, which measured 0.2x: every access
        // ended up taking the cold path.)
        //
        // The cache holds [chunk_start, chunk_end - 8], so `reg > hi` is the
        // size-aware upper bound for every access size up to 8 - the byte and
        // the multi-byte cases share this single form.
        //
        // BOTH compares stay. `reg <= hi` alone does not prove `reg >= lo`, and
        // the cold body does not catch the gap: it runs the full region
        // verifier, which answers a different question ("are these 8 bytes
        // inside SOME live chunk") and therefore accepts an address that walked
        // into the neighbouring chunk. Measured with the lower compare removed:
        // the pretraining bench ran 19 399 -> 15 966 ms/step (18 %), and a
        // 64-byte allocation read at `p + 64 + 16` - a runtime offset, so the
        // compile-time checker cannot see it - printed a value where the same
        // program traps with the compare in place. The lower compare is what
        // makes `unchecked_access` sound: span coalescing and the redundant
        // check dedup only ever drop an access whose chunk the previous
        // verified access already established, and that claim is exactly what
        // this compare carries. Do not remove it for the 18 %.
        self.emitCmpRegAbs(reg, @intCast(DATA_VADDR + 0xC0));
        const j_cold1 = self.emitJccReloc(0x2, .code_offset, 0, self.cur_fn_idx); // jb
        self.emitCmpRegAbs(reg, @intCast(DATA_VADDR + 0xC8));
        const j_cold2 = self.emitJccReloc(0x7, .code_offset, 0, self.cur_fn_idx); // ja

        // Nothing is clobbered here: r11 may be a cached constant and the
        // access's own register still holds the pointer.
        const ok_pos = self.code_len;

        self.deferred_ptr_cold[self.deferred_ptr_cold_count] = .{
            .j_cold1 = j_cold1,
            .j_cold2 = j_cold2,
            .reg = reg,
            .access_bytes = access_bytes,
            .resume_pos = ok_pos,
        };
        self.deferred_ptr_cold_count += 1;
    }

    /// Flush the cold bodies deferred since the last call. Must run right after
    /// a function's (or helper routine's) epilogue so they land past every block
    /// that could otherwise fall through into them.
    /// `mid_stream` says whether the instruction stream carries on right after
    /// these bodies. At a function's end it does not, and forgetting the cache
    /// costs nothing; in the middle of a function the reads that come next go to
    /// the homes, so the private values have to be written back on the way out.
    fn emitDeferredPtrCold(self: *IRCodegen, mid_stream: bool) void {
        // Out-of-line region: reached by a jump from somewhere inside a block,
        // so it inherits no SSE register state from the code emitted before it.
        if (mid_stream) self.fpCacheFlushAll() else self.fpCacheDropAll(0xFFFF, 0xFFFF, true);
        for (self.deferred_ptr_cold[0..self.deferred_ptr_cold_count]) |dc| {
            const body = self.code_len;
            self.relocs[dc.j_cold1].target_id = body;
            self.relocs[dc.j_cold2].target_id = body;
            self.emitPtrColdBody(dc.reg, dc.access_bytes, dc.resume_pos);
        }
        self.deferred_ptr_cold_count = 0;
    }

    /// Put the deferred cold bodies here, jumped over, because the table is
    /// full and the stream has to keep deferring. Each body ends by jumping back
    /// to its own access, so the only thing the fall-through path needs is one
    /// jump over the lot - the hot stream stays free of trampolines, and no
    /// helper call ever lands between two instructions of the program.
    fn flushDeferredPtrColdInline(self: *IRCodegen) void {
        if (self.deferred_ptr_cold_count == 0) return;
        const j_over = self.emitJmpReloc(.code_offset, 0, self.cur_fn_idx);
        self.emitDeferredPtrCold(true);
        self.relocs[j_over].target_id = self.code_len;
    }

    /// The cold half of the pointer check: NULL / kernel-range / heap-range
    /// screening plus the call into the verifier. Never taken by a correct
    /// program. Ends by jumping back to the access's continuation.
    fn emitPtrColdBody(self: *IRCodegen, reg: u8, access_bytes: u8, resume_at: u32) void {
        const trap_kind: TargetKind = switch (access_bytes) {
            4 => .chk_heap4_fn,
            8 => .chk_heap8_fn,
            else => .chk_heap1_fn,
        };
        // 4-entry inline chunk cache scan. The access site already tested entry
        // e0 ([0xC0..0xC8]) inline; reaching this cold body means e0 missed. Try
        // e1 ([0xD0]), e2 ([0xE0]), e3 ([0xF0]) before the expensive full
        // verifier. A hit means `reg` lies within an exactly-verified live chunk
        // [start, end-8], so the access is safe and we resume it directly -- the
        // same guarantee the e0 fast path gives, just for three more chunks.
        // This is what stops loops that alternate between up to four live chunks
        // (matrix multiply, k-means, n-body) from re-verifying on every access.
        // All four entries miss -> fall through to the NULL/kernel/heap screen
        // and the full slab verifier below, which re-installs via FIFO shift.
        // The jumps use the reloc API (not raw rel8) so the instruction-shrink
        // pass keeps every distance correct.
        for ([_]u32{ 0xD0, 0xE0, 0xF0 }) |elo| {
            self.emitCmpRegAbs(reg, @intCast(DATA_VADDR + elo));
            const j_next1 = self.emitJccReloc(0x2, .code_offset, 0, self.cur_fn_idx); // jb next
            self.emitCmpRegAbs(reg, @intCast(DATA_VADDR + elo + 8));
            const j_next2 = self.emitJccReloc(0x7, .code_offset, 0, self.cur_fn_idx); // ja next
            _ = self.emitJmpReloc(.code_offset, resume_at, self.cur_fn_idx); // hit -> resume access
            const next_pos = self.code_len;
            self.relocs[j_next1].target_id = next_pos;
            self.relocs[j_next2].target_id = next_pos;
        }
        self.emitCmpRegImm32(reg, 4096);
        const jb_trap = self.code_len + 1;
        self.emit8(0x72);
        self.emit8(0); // jb .trap
        self.emitRex(reg, reg);
        self.emit8(0x85);
        self.emitModRM(3, reg, reg); // test reg, reg
        const js_trap = self.code_len + 1;
        self.emit8(0x78);
        self.emit8(0); // js .trap
        self.emitCmpRegAbs(reg, @intCast(DATA_VADDR + 0x88)); // heap_min
        const jb_ok1 = self.code_len + 1;
        self.emit8(0x72);
        self.emit8(0); // jb .ok
        self.emitCmpRegAbs(reg, @intCast(DATA_VADDR + 0x90)); // heap_max
        const jae_ok2 = self.code_len + 1;
        self.emit8(0x73);
        self.emit8(0); // jae .ok
        self.pushReg(reg);
        self.emitCallReloc(trap_kind, 0);
        self.popReg(reg);
        const jmp_ok = self.code_len + 1;
        self.emit8(0xEB);
        self.emit8(0); // jmp .ok

        const trap_pos = self.code_len;
        self.code[jb_trap] = @intCast(trap_pos - (jb_trap + 1));
        self.code[js_trap] = @intCast(trap_pos - (js_trap + 1));
        self.emit8(0x0F);
        self.emit8(0x0B); // ud2

        const ok_pos = self.code_len;
        self.code[jb_ok1] = @intCast(ok_pos - (jb_ok1 + 1));
        self.code[jae_ok2] = @intCast(ok_pos - (jae_ok2 + 1));
        self.code[jmp_ok] = @intCast(ok_pos - (jmp_ok + 1));
        _ = self.emitJmpReloc(.code_offset, resume_at, self.cur_fn_idx);
    }

    /// Pointer check for every non-hottest site (allocator, strings, arrays,
    /// maps, channels, ...): the original fully inline form, so behaviour there
    /// is unchanged.
    fn emitPtrTrap(self: *IRCodegen, reg: u8) void {
        self.emitPtrTrapNInline(reg, 1);
    }

    fn emitPtrTrapNInline(self: *IRCodegen, reg: u8, access_bytes: u8) void {
        std.debug.assert(reg != 4);
        // This form puts the verifier call between two instructions of the
        // program, and a call empties the SSE cache on the way out. Emptying is
        // sound only for values whose home is current: a private FP result has no
        // home store at all, the register is its only copy, so write those back
        // first or the next read computes with a number nobody ever stored. The
        // deferred form needs none of this - its call sits in a cold body the
        // fall-through path never enters.
        self.fpCacheFlushAll();
        const trap_kind: TargetKind = switch (access_bytes) {
            4 => .chk_heap4_fn,
            8 => .chk_heap8_fn,
            else => .chk_heap1_fn,
        };

        // Fast path: single-thread last-checked chunk inline cache [DATA_VADDR+0xC0..+0xC8]
        self.emitCmpRegAbs(reg, @intCast(DATA_VADDR + 0xC8));
        const jae_slow1 = self.code_len + 1;
        self.emit8(0x73);
        self.emit8(0); // jae .slow

        var fast_ok_patch: usize = 0;
        var jb_slow2: usize = 0;
        if (access_bytes <= 1) {
            self.emitCmpRegAbs(reg, @intCast(DATA_VADDR + 0xC0));
            fast_ok_patch = self.code_len + 1;
            self.emit8(0x73);
            self.emit8(0); // jae .ok
        } else {
            self.emitCmpRegAbs(reg, @intCast(DATA_VADDR + 0xC0));
            jb_slow2 = self.code_len + 1;
            self.emit8(0x72);
            self.emit8(0); // jb .slow
            self.emitCmpRegAbs(reg, @intCast(DATA_VADDR + 0xC8));
            fast_ok_patch = self.code_len + 1;
            self.emit8(0x76);
            self.emit8(0); // jbe .ok
        }

        const slow_pos = self.code_len;
        self.code[jae_slow1] = @intCast(slow_pos - (jae_slow1 + 1));
        if (jb_slow2 != 0) self.code[jb_slow2] = @intCast(slow_pos - (jb_slow2 + 1));

        self.emitCmpRegImm32(reg, 4096);
        const jb_trap = self.code_len + 1;
        self.emit8(0x72);
        self.emit8(0); // jb .trap
        self.emitRex(reg, reg);
        self.emit8(0x85);
        self.emitModRM(3, reg, reg); // test reg, reg
        const js_trap = self.code_len + 1;
        self.emit8(0x78);
        self.emit8(0); // js .trap
        self.emitCmpRegAbs(reg, @intCast(DATA_VADDR + 0x88)); // heap_min
        const jb_ok1 = self.code_len + 1;
        self.emit8(0x72);
        self.emit8(0); // jb .ok
        self.emitCmpRegAbs(reg, @intCast(DATA_VADDR + 0x90)); // heap_max
        const jae_ok2 = self.code_len + 1;
        self.emit8(0x73);
        self.emit8(0); // jae .ok
        self.pushReg(reg);
        self.emitCallReloc(trap_kind, 0);
        self.popReg(reg);
        const jmp_ok = self.code_len + 1;
        self.emit8(0xEB);
        self.emit8(0); // jmp .ok

        const trap_pos = self.code_len;
        self.code[jb_trap] = @intCast(trap_pos - (jb_trap + 1));
        self.code[js_trap] = @intCast(trap_pos - (js_trap + 1));
        self.emit8(0x0F);
        self.emit8(0x0B); // ud2

        const ok_pos = self.code_len;
        self.code[fast_ok_patch] = @intCast(ok_pos - (fast_ok_patch + 1));
        self.code[jb_ok1] = @intCast(ok_pos - (jb_ok1 + 1));
        self.code[jae_ok2] = @intCast(ok_pos - (jae_ok2 + 1));
        self.code[jmp_ok] = @intCast(ok_pos - (jmp_ok + 1));
    }

    /// Prove that the full span [ptr, ptr + d1*d2*8) lies inside one live
    /// chunk or region, before the @gemm_f64 kernel touches it unchecked.
    ///
    /// `emitCheckPtrLenRegs` is `__lir_chk_ptr_n(ptr, len)`, which for a slab
    /// pointer locates the containing chunk through the bitmap and then
    /// compares against that chunk's exact payload end, so passing an element
    /// count times 8 does check every byte and not just the first one.
    ///
    /// A zero or negative product is left to the kernel: `__lir_chk_ptr_n`
    /// returns immediately for a zero length, and traps for a negative one,
    /// which is the same verdict the kernel would reach.
    fn emitGemmSpanCheck(self: *IRCodegen, ptr_v: u16, d1_v: u16, d2_v: u16) void {
        // Every register this routine touches must be one the allocator never
        // hands to a vreg (rax, rcx, rdx, r11). rdi/rsi are in
        // ALL_ALLOC_REGS: using them here overwrote a live argument vreg's
        // home register, and the following `loadVregToReg` then saw the vreg
        // already "in" the register and emitted no move, so the check ran on
        // the previous argument's pointer instead.
        self.loadVregToReg(d1_v, 0);
        self.loadVregToReg(d2_v, 11); // r11 = d2
        self.emitImulRegReg(0, 11);
        // jo -> the wrapped product is not a length, so check the full address
        // range instead by trapping. A wrapped span is always a bug.
        const span_ok = self.emitJccReloc(0x1, .code_offset, 0, 0); // jno
        self.emit8(0x0F);
        self.emit8(0x0B); // ud2
        self.relocs[span_ok].target_id = self.code_len;
        // `imul` + `jno` does NOT bound the `* 8` shift: m = k = 1 << 31 gives
        // a product of 2^62, which is representable (OF=0), and `shl rax, 3`
        // then wraps it to exactly 0. A zero length passes the span check and
        // the kernel reads nothing. Reject any element count that would wrap
        // the byte span before the shift: elems >= 2^60 -> ud2.
        self.emit8(0x48); // mov rdx, rax
        self.emit8(0x89);
        self.emit8(0xC2);
        self.emit8(0x48); // shr rdx, 60
        self.emit8(0xC1);
        self.emit8(0xEA);
        self.emit8(60);
        self.emit8(0x48); // test rdx, rdx
        self.emit8(0x85);
        self.emit8(0xD2);
        self.emit8(0x74); // jz +2 (skip the ud2)
        self.emit8(0x02);
        self.emit8(0x0F);
        self.emit8(0x0B); // ud2
        self.emit8(0x48);
        self.emit8(0xC1);
        self.emit8(0xE0);
        self.emit8(3); // shl rax, 3
        self.movRegReg(1, 0); // rcx = len
        self.loadVregToReg(ptr_v, 11); // r11 = ptr
        self.emitCheckPtrLenRegs(11, 1);
    }

    /// shr r64<reg>, imm8 (REX.W C1 /5 ib)
    fn emitShrImmReg(self: *IRCodegen, reg: u8, sh: u8) void {
        self.emit8(if (reg >= 8) 0x49 else 0x48);
        self.emit8(0xC1);
        self.emit8(0xE8 | (reg & 7));
        self.emit8(sh);
    }

    /// and r64<reg>, imm32 sign-extended (REX.W 81 /4 id)
    fn emitAndImmReg(self: *IRCodegen, reg: u8, imm: u32) void {
        self.emit8(if (reg >= 8) 0x49 else 0x48);
        self.emit8(0x81);
        self.emit8(0xE0 | (reg & 7));
        self.emit32(imm);
    }

    /// Trap (ud2) when the previous compare/test satisfied `cc`. The jump
    /// skips the ud2 on the inverted condition; `cc` is the condition that
    /// means "invalid", e.g. 0x4 = jz for "is zero".
    fn emitTrapIf(self: *IRCodegen, cc: u8) void {
        const ok = self.emitJccReloc(cc ^ 1, .code_offset, 0, 0);
        self.emit8(0x0F);
        self.emit8(0x0B); // ud2
        self.relocs[ok].target_id = self.code_len;
    }

    /// Span-check one `@ce_head_f64` buffer. The length (in elements) is one of
    ///   .n_times_d  n_pos * d       (h2, dh2)
    ///   .n          n_pos           (targets)
    ///   .d_times_v  d * v           (head, dhead)
    /// with d and v saved on the stack by emitCeHeadValidation at [rsp+8] and
    /// [rsp+16], and n_pos reloaded from its vreg on every check because
    /// __lir_chk_ptr_n clobbers every caller-saved GPR.
    const CeSpanMode = enum { n_times_d, n, d_times_v };

    fn emitCeHeadSpanCheck(self: *IRCodegen, args: []const u16, ptr_v: u16, mode: CeSpanMode) void {
        // Scratch registers are r11 and rcx only: both are outside the
        // allocator's pools, so writing them cannot clobber a live vreg home.
        // (rdi/rsi are in ALL_ALLOC_REGS; using them here overwrote an
        // argument vreg living in one of them, and the next loadVregToReg
        // then saw the vreg "already in place" and emitted no move.)
        switch (mode) {
            .n_times_d => {
                self.loadVregToReg(args[5], 0); // rax = n_pos
                self.emitMemLoadDisp(2, 4, 8); // rdx = d
                self.emitImulRegReg(0, 2);
            },
            .n => {
                self.loadVregToReg(args[5], 0);
            },
            .d_times_v => {
                self.emitMemLoadDisp(0, 4, 8); // rax = d (pushed first)
                self.emitMemLoadDisp(2, 4, 0); // rdx = v (pushed last)
                self.emitImulRegReg(0, 2);
            },
        }
        // A wrapped product is not a length.
        const span_ok = self.emitJccReloc(0x1, .code_offset, 0, 0); // jno
        self.emit8(0x0F);
        self.emit8(0x0B); // ud2
        self.relocs[span_ok].target_id = self.code_len;
        // `imul` + `jno` does not bound the `* 8` shift: elems >= 2^60 would
        // wrap the byte span. Reject before the shift.
        self.movRegReg(2, 0); // rdx = rax
        self.emitShrImmReg(2, 60);
        self.emitRex(2, 2);
        self.emit8(0x85);
        self.emitModRM(3, 2, 2); // test rdx, rdx
        self.emitTrapIf(0x5); // jnz -> trap
        self.emit8(0x48);
        self.emit8(0xC1);
        self.emit8(0xE0);
        self.emit8(3); // shl rax, 3
        self.movRegReg(1, 0); // rcx = len
        self.loadVregToReg(ptr_v, 11); // r11 = ptr
        self.emitCheckPtrLenRegs(11, 1);
    }

    // ── @swiglu_* / @dwconv1d_* / @win_attn_* span checks ──────────────
    //
    // Scratch registers are rax, rcx, rdx and r11 only: all four are outside
    // the allocator's pools, so none of this can clobber a live vreg home.
    // Intermediate scalars live on the stack across __lir_chk_ptr_n calls and
    // are reloaded for every check.

    /// Span-check the pointer held in `ptr_v` for `rax` elements. Traps when
    /// the count is >= 2^60 (which also rejects any negative count, since
    /// `shr 60` of a negative value is non-zero) and when `* 8` would wrap.
    /// Then calls __lir_chk_ptr_n on the full byte span.
    fn emitAuxSpanRax(self: *IRCodegen, ptr_v: u16) void {
        self.movRegReg(11, 0);
        self.emitShrImmReg(11, 60);
        self.emitRex(11, 11);
        self.emit8(0x85);
        self.emitModRM(3, 11, 11);
        self.emitTrapIf(0x5); // jnz -> trap
        self.emit8(0x48);
        self.emit8(0xC1);
        self.emit8(0xE0);
        self.emit8(3); // shl rax, 3
        self.movRegReg(1, 0); // rcx = len
        self.loadVregToReg(ptr_v, 11); // r11 = ptr
        self.emitCheckPtrLenRegs(11, 1);
    }

    /// Span-check `ptr_v` for `[rsp+disp_a] * [rsp+disp_b]` elements.
    fn emitAuxSpanMulStack(self: *IRCodegen, ptr_v: u16, disp_a: i32, disp_b: i32) void {
        self.emitMemLoadDisp(0, 4, disp_a);
        self.emitMemLoadDisp(11, 4, disp_b);
        self.emitImulRegReg(0, 11);
        const ok = self.emitJccReloc(0x1, .code_offset, 0, 0); // jno
        self.emit8(0x0F);
        self.emit8(0x0B); // ud2 (wrapped product)
        self.relocs[ok].target_id = self.code_len;
        self.emitAuxSpanRax(ptr_v);
    }

    /// Span-check `ptr_v` for `[rsp+disp]` elements.
    fn emitAuxSpanStack(self: *IRCodegen, ptr_v: u16, disp: i32) void {
        self.emitMemLoadDisp(0, 4, disp);
        self.emitAuxSpanRax(ptr_v);
    }

    /// Span-check the pointer stored at `[rsp+ptr_disp]` for
    /// `[rsp+disp_a] * [rsp+disp_b]` elements.
    fn emitAuxSpanMemPtrMulStack(self: *IRCodegen, ptr_disp: i32, disp_a: i32, disp_b: i32) void {
        self.emitMemLoadDisp(0, 4, disp_a);
        self.emitMemLoadDisp(11, 4, disp_b);
        self.emitImulRegReg(0, 11);
        const ok = self.emitJccReloc(0x1, .code_offset, 0, 0);
        self.emit8(0x0F);
        self.emit8(0x0B);
        self.relocs[ok].target_id = self.code_len;
        self.movRegReg(11, 0);
        self.emitShrImmReg(11, 60);
        self.emitRex(11, 11);
        self.emit8(0x85);
        self.emitModRM(3, 11, 11);
        self.emitTrapIf(0x5);
        self.emit8(0x48);
        self.emit8(0xC1);
        self.emit8(0xE0);
        self.emit8(3);
        self.movRegReg(1, 0); // rcx = len
        self.emitMemLoadDisp(11, 4, ptr_disp); // r11 = ptr
        self.emitCheckPtrLenRegs(11, 1);
    }

    /// `vreg` must be >= 0 (signed). Loads it into rax, traps when negative,
    /// and leaves the value in rax for the caller to push.
    fn emitAuxLoadNonNeg(self: *IRCodegen, v: u16) void {
        self.loadVregToReg(v, 0);
        self.emitRex(0, 0);
        self.emit8(0x85);
        self.emitModRM(3, 0, 0);
        self.emitTrapIf(0x8); // js -> trap
    }

    fn emitSwigluFwdValidation(self: *IRCodegen, args: []const u16) void {
        // n < 0 traps; n == 0 passes the span checks (zero length) and the
        // kernel returns immediately.
        self.emitAuxLoadNonNeg(args[3]);
        self.pushReg(0);
        self.emitAuxSpanStack(args[0], 0); // g
        self.emitAuxSpanStack(args[1], 0); // u
        self.emitAuxSpanStack(args[2], 0); // out
        self.addRspImm(8);
    }

    fn emitSwigluBwdValidation(self: *IRCodegen, args: []const u16) void {
        self.emitAuxLoadNonNeg(args[5]);
        self.pushReg(0);
        self.emitAuxSpanStack(args[0], 0); // da
        self.emitAuxSpanStack(args[1], 0); // g
        self.emitAuxSpanStack(args[2], 0); // u
        self.emitAuxSpanStack(args[3], 0); // dg
        self.emitAuxSpanStack(args[4], 0); // du
        self.addRspImm(8);
    }

    fn emitDwconv1dFwdValidation(self: *IRCodegen, args: []const u16) void {
        // t_len >= 0, 0 < d <= 0xFFFFFF, 0 < win <= 64.
        self.emitAuxLoadNonNeg(args[3]);
        self.pushReg(0); // [rsp+16] = t_len later
        self.loadVregToReg(args[4], 0);
        self.emitRex(0, 0);
        self.emit8(0x85);
        self.emitModRM(3, 0, 0);
        self.emitTrapIf(0xE); // jle -> trap (d <= 0)
        self.emitCmpRegImm32(0, 0xFFFFFF);
        self.emitTrapIf(0x7); // ja -> trap
        self.pushReg(0); // [rsp+8] = d
        self.loadVregToReg(args[5], 0);
        self.emitRex(0, 0);
        self.emit8(0x85);
        self.emitModRM(3, 0, 0);
        self.emitTrapIf(0xE); // jle -> trap (win <= 0)
        self.emitCmpRegImm32(0, 64);
        self.emitTrapIf(0x7); // ja -> trap
        self.pushReg(0); // [rsp+0] = win
        // Stack: [rsp]=win, [rsp+8]=d, [rsp+16]=t_len.
        self.emitAuxSpanMulStack(args[0], 16, 8); // x: t_len * d
        self.emitAuxSpanMulStack(args[1], 8, 0); // w: d * win
        self.emitAuxSpanMulStack(args[2], 16, 8); // out: t_len * d
        self.addRspImm(24);
    }

    fn emitDwconv1dBwdValidation(self: *IRCodegen, args: []const u16) void {
        // packed = d | (win << 32); bits above 48 trap, d in [1, 0xFFFFFF],
        // win in [1, 64], t_len >= 0.
        self.loadVregToReg(args[6], 0);
        self.movRegReg(11, 0);
        self.emitShrImmReg(11, 48);
        self.emitRex(11, 11);
        self.emit8(0x85);
        self.emitModRM(3, 11, 11);
        self.emitTrapIf(0x5); // jnz -> trap
        self.emitAuxLoadNonNeg(args[5]);
        self.pushReg(0); // [rsp+16] = t_len (after two more pushes)
        // d = packed & 0xFFFFFFFF (zero-extended)
        self.loadVregToReg(args[6], 0);
        self.movRegReg(1, 0);
        self.emit8(0x48);
        self.emit8(0xC1);
        self.emit8(0xE1);
        self.emit8(32); // shl rcx, 32
        self.emitShrImmReg(1, 32); // shr rcx, 32
        self.emitRex(1, 1);
        self.emit8(0x85);
        self.emitModRM(3, 1, 1);
        self.emitTrapIf(0x4); // jz -> trap (d == 0)
        self.emitCmpRegImm32(1, 0xFFFFFF);
        self.emitTrapIf(0x7); // ja -> trap
        self.pushReg(1); // [rsp+8] = d
        // win = (packed >> 32) & 0xFFFF
        self.loadVregToReg(args[6], 0);
        self.movRegReg(1, 0);
        self.emitShrImmReg(1, 32);
        self.emitAndImmReg(1, 0xFFFF);
        self.emitRex(1, 1);
        self.emit8(0x85);
        self.emitModRM(3, 1, 1);
        self.emitTrapIf(0x4); // jz -> trap (win == 0)
        self.emitCmpRegImm32(1, 64);
        self.emitTrapIf(0x7); // ja -> trap
        self.pushReg(1); // [rsp+0] = win
        // Stack: [rsp]=win, [rsp+8]=d, [rsp+16]=t_len.
        self.emitAuxSpanMulStack(args[0], 16, 8); // x
        self.emitAuxSpanMulStack(args[1], 8, 0); // w
        self.emitAuxSpanMulStack(args[2], 16, 8); // dout
        self.emitAuxSpanMulStack(args[3], 16, 8); // dx
        self.emitAuxSpanMulStack(args[4], 8, 0); // dw
        self.addRspImm(24);
    }

    /// Validate dims = d | (dqk << 16) | (win << 32): bits above 47 trap,
    /// d in [1, 0xFFFF], dqk in [1, 0xFFFF], win in [1, 64]. Pushes d, dqk,
    /// win onto the stack in that order (so [rsp]=win, [rsp+8]=dqk, [rsp+16]=d
    /// after the caller's own pushes).
    fn emitAttnDimsValidation(self: *IRCodegen, dims_v: u16) void {
        self.loadVregToReg(dims_v, 0);
        self.movRegReg(11, 0);
        self.emitShrImmReg(11, 48);
        self.emitRex(11, 11);
        self.emit8(0x85);
        self.emitModRM(3, 11, 11);
        self.emitTrapIf(0x5); // bits above 47 -> trap
        // d
        self.loadVregToReg(dims_v, 0);
        self.movRegReg(1, 0);
        self.emitAndImmReg(1, 0xFFFF);
        self.emitRex(1, 1);
        self.emit8(0x85);
        self.emitModRM(3, 1, 1);
        self.emitTrapIf(0x4); // d == 0 -> trap
        self.pushReg(1);
        // dqk
        self.loadVregToReg(dims_v, 0);
        self.movRegReg(1, 0);
        self.emitShrImmReg(1, 16);
        self.emitAndImmReg(1, 0xFFFF);
        self.emitRex(1, 1);
        self.emit8(0x85);
        self.emitModRM(3, 1, 1);
        self.emitTrapIf(0x4);
        self.pushReg(1);
        // win
        self.loadVregToReg(dims_v, 0);
        self.movRegReg(1, 0);
        self.emitShrImmReg(1, 32);
        self.emitAndImmReg(1, 0xFFFF);
        self.emitRex(1, 1);
        self.emit8(0x85);
        self.emitModRM(3, 1, 1);
        self.emitTrapIf(0x4);
        self.emitCmpRegImm32(1, 64);
        self.emitTrapIf(0x7); // win > 64 -> trap
        self.pushReg(1);
    }

    fn emitWinAttnFwdValidation(self: *IRCodegen, args: []const u16) void {
        self.emitAuxLoadNonNeg(args[4]); // t_len >= 0
        self.pushReg(0);
        self.emitAttnDimsValidation(args[5]);
        // Stack: [rsp]=win, [rsp+8]=dqk, [rsp+16]=d, [rsp+24]=t_len.
        self.emitAuxSpanMulStack(args[0], 24, 8); // q: t_len * dqk
        self.emitAuxSpanMulStack(args[1], 24, 8); // k
        self.emitAuxSpanMulStack(args[2], 24, 16); // v: t_len * d
        self.emitAuxSpanMulStack(args[3], 24, 16); // out
        self.addRspImm(32);
    }

    fn emitWinAttnBwdValidation(self: *IRCodegen, args: []const u16) void {
        self.emitAuxLoadNonNeg(args[1]); // t_len >= 0
        self.pushReg(0); // [rsp+24] after the three dims pushes
        self.emitAttnDimsValidation(args[2]);
        // Stack: [rsp]=win, [rsp+8]=dqk, [rsp+16]=d, [rsp+24]=t_len.
        // The ptrs array itself: 7 elements.
        self.mov64imm(0, 7);
        self.emitAuxSpanRax(args[0]);
        // Read ptrs[6..0] from the (now verified) array and push them so the
        // final layout is [rsp+0]=ptrs[0] .. [rsp+48]=ptrs[6].
        var k: i64 = 6;
        while (k >= 0) : (k -= 1) {
            self.loadVregToReg(args[0], 0);
            self.emitMemLoadDisp(0, 0, @intCast(k * 8));
            self.pushReg(0);
        }
        // Stack: [rsp+0..48]=ptrs[0..6], [rsp+56]=win, [rsp+64]=dqk,
        // [rsp+72]=d, [rsp+80]=t_len.
        // q(0), k(1), dq(4), dk(5): t_len * dqk
        self.emitAuxSpanMemPtrMulStack(0, 80, 64);
        self.emitAuxSpanMemPtrMulStack(8, 80, 64);
        self.emitAuxSpanMemPtrMulStack(32, 80, 64);
        self.emitAuxSpanMemPtrMulStack(40, 80, 64);
        // v(2), datt(3), dv(6): t_len * d
        self.emitAuxSpanMemPtrMulStack(16, 80, 72);
        self.emitAuxSpanMemPtrMulStack(24, 80, 72);
        self.emitAuxSpanMemPtrMulStack(48, 80, 72);
        self.addRspImm(88);
    }

    /// Validate a @ce_head_f64 call's meta and prove every touched byte span
    /// is live memory. Leaves the stack exactly as it found it.
    ///
    /// meta = v | d<<24 | backward<<48; any bit above 48, v==0, d==0, v>512 or
    /// n_pos<0 traps. When the backward bit is set, dhead and dh2 are also
    /// span-checked (the kernel traps on aliasing with inputs or each other).
    ///
    /// d and v are pushed on the stack because __lir_chk_ptr_n clobbers every
    /// caller-saved GPR; the vregs stay in memory, so n_pos, the meta and the
    /// pointers are reloaded from their vregs for each check.
    fn emitCeHeadValidation(self: *IRCodegen, args: []const u16) void {
        // meta >> 49 != 0 -> trap
        self.loadVregToReg(args[6], 0);
        self.movRegReg(1, 0);
        self.emitShrImmReg(1, 49);
        self.emitRex(1, 1);
        self.emit8(0x85);
        self.emitModRM(3, 1, 1);
        self.emitTrapIf(0x5); // jnz -> trap

        // d = (meta >> 24) & 0xFFFFFF -> r1 ; v = meta & 0xFFFFFF -> r2
        self.movRegReg(1, 0);
        self.emitShrImmReg(1, 24);
        self.emitAndImmReg(1, 0xFFFFFF);
        self.movRegReg(2, 0);
        self.emitAndImmReg(2, 0xFFFFFF);

        // v == 0 -> trap
        self.emitRex(2, 2);
        self.emit8(0x85);
        self.emitModRM(3, 2, 2);
        self.emitTrapIf(0x4); // jz
        // d == 0 -> trap
        self.emitRex(1, 1);
        self.emit8(0x85);
        self.emitModRM(3, 1, 1);
        self.emitTrapIf(0x4); // jz
        // v > 512 -> trap (unsigned above)
        self.emitCmpRegImm32(2, 512);
        self.emitTrapIf(0x7); // ja
        // n_pos < 0 -> trap
        self.loadVregToReg(args[5], 0);
        self.emitRex(0, 0);
        self.emit8(0x85);
        self.emitModRM(3, 0, 0);
        self.emitTrapIf(0x8); // js

        // Keep d and v across the span checks: [rsp+8] = d, [rsp+16] = v.
        self.pushReg(1);
        self.pushReg(2);

        // Forward inputs: h2 (n*d), targets (n), head (d*v).
        self.emitCeHeadSpanCheck(args, args[0], .n_times_d);
        self.emitCeHeadSpanCheck(args, args[2], .n);
        self.emitCeHeadSpanCheck(args, args[1], .d_times_v);

        // Backward outputs only when the backward bit is set: dhead (d*v),
        // dh2 (n*d).
        self.loadVregToReg(args[6], 0);
        self.movRegReg(1, 0);
        self.emitShrImmReg(1, 48);
        self.emitAndImmReg(1, 1);
        self.emitRex(1, 1);
        self.emit8(0x85);
        self.emitModRM(3, 1, 1);
        const skip_bwd = self.emitJccReloc(0x4, .code_offset, 0, 0); // jz -> skip
        self.emitCeHeadSpanCheck(args, args[3], .d_times_v);
        self.emitCeHeadSpanCheck(args, args[4], .n_times_d);
        self.relocs[skip_bwd].target_id = self.code_len;

        self.popReg(2);
        self.popReg(1);
    }

    fn emitCheckPtrLenRegs(self: *IRCodegen, ptr_reg: u8, len_reg: u8) void {
        self.pushReg(len_reg);
        self.pushReg(ptr_reg);
        self.emitCallReloc(.chk_ptr_n_fn, 0);
        self.addRspImm(16);
    }

    /// Reuse the verifier's four-entry, single-thread chunk cache for a complete
    /// f64 span before falling back to __lir_chk_ptr_n. The cache stores the
    /// checked [chunk_start, chunk_end - 8] range; testing the first and last
    /// element starts proves every element in this contiguous span is covered.
    /// A vector op has already rejected non-positive lengths and overflow in
    /// n * 8. Multithreaded code skips this shared cache, matching the runtime's
    /// rule that only single-thread checks install cache entries.
    fn emitCheckPtrSpanCachedRegs(self: *IRCodegen, ptr_reg: u8, len_reg: u8) void {
        std.debug.assert(ptr_reg != len_reg and ptr_reg != 10 and len_reg != 10);
        self.emit8(0x48);
        self.emit8(0x83);
        self.emit8(0x3C);
        self.emit8(0x25);
        self.emit32(@intCast(DATA_VADDR + 0xA0));
        self.emit8(0); // cmp qword [is_multithreaded], 0
        const no_cache = self.emitJccReloc(0x5, .code_offset, 0, self.cur_fn_idx); // jne .slow

        // last_start = ptr + byte_len - sizeof(f64); overflow misses to verifier.
        self.emitLeaRegIdxScaleDisp(10, ptr_reg, len_reg, 0, -8);
        self.emitRex(ptr_reg, 10);
        self.emit8(0x39);
        self.emitModRM(3, ptr_reg, 10); // cmp r10, ptr
        const overflow = self.emitJccReloc(0x2, .code_offset, 0, self.cur_fn_idx); // jb .slow

        const cache_offsets = [_]u32{ 0xC0, 0xD0, 0xE0, 0xF0 };
        var low_misses: [4]u32 = undefined;
        var high_misses: [4]u32 = undefined;
        var cache_hits: [4]u32 = undefined;
        for (cache_offsets, 0..) |offset, i| {
            if (i > 0) {
                const next_entry = self.code_len;
                self.relocs[low_misses[i - 1]].target_id = next_entry;
                self.relocs[high_misses[i - 1]].target_id = next_entry;
            }
            self.emitCmpRegAbs(ptr_reg, @intCast(DATA_VADDR + offset));
            low_misses[i] = self.emitJccReloc(0x2, .code_offset, 0, self.cur_fn_idx); // jb next
            self.emitCmpRegAbs(10, @intCast(DATA_VADDR + offset + 8));
            high_misses[i] = self.emitJccReloc(0x7, .code_offset, 0, self.cur_fn_idx); // ja next
            cache_hits[i] = self.emitJmpReloc(.code_offset, 0, self.cur_fn_idx);
        }
        const slow = self.code_len;
        self.relocs[no_cache].target_id = slow;
        self.relocs[overflow].target_id = slow;
        self.relocs[low_misses[3]].target_id = slow;
        self.relocs[high_misses[3]].target_id = slow;
        self.emitCheckPtrLenRegs(ptr_reg, len_reg);
        const done = self.code_len;
        for (cache_hits) |hit| self.relocs[hit].target_id = done;
    }

    fn emitByteZeroQwords(self: *IRCodegen) void {
        self.xorReg(0, 0);
        self.emit8(0xFC); // cld
        self.emit8(0xF3);
        self.emit8(0x48);
        self.emit8(0xAB); // rep stosq
    }

    fn emitByteCopy(self: *IRCodegen) void {
        self.emit8(0xFC);
        self.emit8(0xF3);
        self.emit8(0xA4);
    }

    // ═══════════════════════════════════════════════════════════
    // Runtime Helper Routines (printInt, slab malloc/free, split)
    // ═══════════════════════════════════════════════════════════

    fn emitPrintIntRoutine(self: *IRCodegen) void {
        self.printint_offset = self.code_len;
        self.subRspImm(40);
        self.emit8(0x48);
        self.emit8(0x8D);
        self.emit8(0x74);
        self.emit8(0x24);
        self.emit8(39);
        self.emit8(0xC6);
        self.emit8(0x06);
        self.emit8('\n');
        self.emit8(0x48);
        self.emit8(0x89);
        self.emit8(0xF8);
        self.emit8(0x45);
        self.emit8(0x31);
        self.emit8(0xC0);
        self.emit8(0x48);
        self.emit8(0x85);
        self.emit8(0xC0);
        self.emit8(0x79);
        self.emit8(9);
        self.emit8(0x48);
        self.emit8(0xF7);
        self.emit8(0xD8);
        self.emit8(0x41);
        self.emit8(0xB8);
        self.emit32(1);

        // Unsigned divide by 10 via multiply-high: floor(x / 10) is
        // (x * 0xCCCCCCCCCCCCCCCD) >> 67 for every u64 value.
        self.mov64imm(9, 0xCCCCCCCCCCCCCCCD);
        const div_loop = self.code_len;
        self.movRegReg(10, 0); // preserve the current magnitude for remainder
        self.emit8(0x49);
        self.emit8(0xF7);
        self.emit8(0xE1); // mul r9 -> rdx:rax
        self.movRegReg(0, 2);
        self.emit8(0x48);
        self.emit8(0xC1);
        self.emit8(0xE8);
        self.emit8(3); // quotient in rax
        self.emit8(0x48);
        self.emit8(0x8D);
        self.emit8(0x14);
        self.emit8(0x80); // lea rdx, [rax + rax*4]
        self.emit8(0x48);
        self.emit8(0xD1);
        self.emit8(0xE2); // shl rdx, 1 => quotient * 10
        self.emit8(0x49);
        self.emit8(0x29);
        self.emit8(0xD2); // sub r10, rdx => remainder
        self.movRegReg(2, 10);
        self.emit8(0x80);
        self.emit8(0xC2);
        self.emit8('0');
        self.emit8(0x48);
        self.emit8(0xFF);
        self.emit8(0xCE);
        self.emit8(0x88);
        self.emit8(0x16); // mov [rsi], al
        self.emit8(0x48);
        self.emit8(0x85);
        self.emit8(0xC0);
        const after_jnz = self.code_len + 2;
        const back_disp: i8 = @intCast(@as(i64, @intCast(div_loop)) - @as(i64, @intCast(after_jnz)));
        self.emit8(0x75);
        self.emit8(@bitCast(back_disp));

        self.emit8(0x4D);
        self.emit8(0x85);
        self.emit8(0xC0);
        self.emit8(0x74);
        self.emit8(6);
        self.emit8(0x48);
        self.emit8(0xFF);
        self.emit8(0xCE);
        self.emit8(0xC6);
        self.emit8(0x06);
        self.emit8('-');

        self.emit8(0x48);
        self.emit8(0x89);
        self.emit8(0xE2);
        self.emit8(0x48);
        self.emit8(0x83);
        self.emit8(0xC2);
        self.emit8(40);
        self.emit8(0x48);
        self.emit8(0x29);
        self.emit8(0xF2);
        self.emit8(0xB8);
        self.emit32(1);
        self.emit8(0xBF);
        self.emit32(1);
        self.syscallInst();
        self.addRspImm(40);
        self.emit8(0xC3);
    }

    fn emitAllocRoutines(self: *IRCodegen) void {
        const FREE_COOKIE: u64 = 0x4C49_5246_5245_4500; // "LIRFREE\0"
        const LIVE_SLAB_BASE: u64 = 0x4C49_524C_0000_0000; // "LIRL..." | class
        const LIVE_MMAP_COOKIE: u64 = 0x4C49_524D_0000_0000; // "LIRM\0\0\0\0"
        // NOTE: the former CANARY_SALT (0xA5A5_5A5A_1234_5678) was removed
        // (docs/CRITICAL_ISSUES_6.md issue #3): the chunk redzone canary is now
        // heap_secret ^ req_size, keyed solely by the per-process CSPRNG
        // secret. A compile-time-public XOR tag contributes no entropy and
        // only made the scheme look fixed-key; the cookies above remain as
        // state tags for header word0 (live vs freed), which is not a secret.
        const SLAB_PAYLOAD_END: u32 = 0xFF000; // 1 MiB slab minus 4 KiB chunk-start bitmap page

        // ── __lir_add_region(rdi=base, rsi=region_size, rdx=word1) ──
        // Clobbers: rax, rcx, rsi, rdx, r8, r10, r11 (preserves r9 & rbx & r12..r15)
        self.add_region_offset = self.code_len;
        self.mov64imm(10, DATA_VADDR);
        // Acquire region_lock [r10 + 0xA8] only when multithreaded ([r10 + 0xA0] != 0)
        self.emit8(0x49);
        self.emit8(0x83);
        self.emit8(0xBA);
        self.emit32(0xA0);
        self.emit8(0); // cmp qword [r10 + 0xA0], 0
        const ar_skip_lock = self.emitJccReloc(0x4, .code_offset, 0, 0);
        const ar_spin = self.code_len;
        self.emit8(0xB8);
        self.emit32(1);
        self.emit8(0x41);
        self.emit8(0x87);
        self.emit8(0x82);
        self.emit32(0xA8); // xchg eax, [r10 + 0xA8]
        self.emit8(0x85);
        self.emit8(0xC0);
        const ar_got_lock = self.emitJccReloc(0x4, .code_offset, 0, 0);
        self.emit8(0xF3);
        self.emit8(0x90);
        _ = self.emitJmpReloc(.code_offset, ar_spin, 0);
        self.relocs[ar_got_lock].target_id = self.code_len;
        self.relocs[ar_skip_lock].target_id = self.code_len;

        // Update heap_min = min(heap_min, rdi) and heap_max = max(heap_max, rdi + rsi)
        self.emit8(0x49);
        self.emit8(0x3B);
        self.emit8(0xBA);
        self.emit32(0x88); // cmp rdi, [r10 + 0x88]
        const ar_min_ok = self.emitJccReloc(0x3, .code_offset, 0, 0); // jae
        self.emit8(0x49);
        self.emit8(0x89);
        self.emit8(0xBA);
        self.emit32(0x88); // mov [r10 + 0x88], rdi
        self.relocs[ar_min_ok].target_id = self.code_len;

        self.emit8(0x48);
        self.emit8(0x01);
        self.emit8(0xFE); // add rsi, rdi (rsi = new_end)
        self.emit8(0x49);
        self.emit8(0x3B);
        self.emit8(0xB2);
        self.emit32(0x90); // cmp rsi, [r10 + 0x90]
        const ar_max_ok = self.emitJccReloc(0x6, .code_offset, 0, 0); // jbe
        self.emit8(0x49);
        self.emit8(0x89);
        self.emit8(0xB2);
        self.emit32(0x90); // mov [r10 + 0x90], rsi
        self.relocs[ar_max_ok].target_id = self.code_len;

        // Scan region_dir to clear overlapping FREED_MMAP entries and capture first free slot in r11
        self.emit8(0x49);
        self.emit8(0x8B);
        self.emit8(0x8A);
        self.emit32(0x98); // mov rcx, [r10 + 0x98] (region_count)
        self.mov64imm(8, DATA_VADDR + 0x100);
        self.xorReg(11, 11);
        self.emit8(0x48);
        self.emit8(0x85);
        self.emit8(0xC9); // test rcx, rcx
        const ar_scan_done = self.emitJccReloc(0x4, .code_offset, 0, 0);
        const ar_scan_loop = self.code_len;
        self.emit8(0x49);
        self.emit8(0x8B);
        self.emit8(0x00); // mov rax, [r8]
        self.emit8(0x48);
        self.emit8(0x85);
        self.emit8(0xC0); // test rax, rax
        const ar_nonempty = self.emitJccReloc(0x5, .code_offset, 0, 0);
        self.emit8(0x4D);
        self.emit8(0x85);
        self.emit8(0xDB); // test r11, r11
        const ar_next_from_empty = self.emitJccReloc(0x5, .code_offset, 0, 0);
        self.movRegReg(11, 8);
        const ar_jmp_next = self.emitJmpReloc(.code_offset, 0, 0);

        self.relocs[ar_nonempty].target_id = self.code_len;
        self.emit8(0x4D);
        self.emit8(0x8B);
        self.emit8(0x50);
        self.emit8(0x08); // mov r10, [r8 + 8]
        self.movRegReg(0, 10);
        self.emit8(0x48);
        self.emit8(0xC1);
        self.emit8(0xE8);
        self.emit8(62); // shr rax, 62
        self.emitCmpRegImm32(0, 2);
        const ar_not_freed = self.emitJccReloc(0x5, .code_offset, 0, 0); // jne
        self.mov64imm(0, 0x0000_FFFF_FFFF_FFFF);
        self.emit8(0x49);
        self.emit8(0x21);
        self.emit8(0xC2); // and r10, rax (old_end)
        self.emit8(0x49);
        self.emit8(0x8B);
        self.emit8(0x00); // mov rax, [r8] (old_base)
        self.emit8(0x48);
        self.emit8(0x39);
        self.emit8(0xF0); // cmp rax, rsi (old_base >= new_end?)
        const ar_no_ovr1 = self.emitJccReloc(0x3, .code_offset, 0, 0); // jae
        self.emit8(0x49);
        self.emit8(0x39);
        self.emit8(0xFA); // cmp r10, rdi (old_end <= new_base?)
        const ar_no_ovr2 = self.emitJccReloc(0x6, .code_offset, 0, 0); // jbe
        // Overlapping stale FREED_MMAP entry: clear it
        self.emit8(0x49);
        self.emit8(0xC7);
        self.emit8(0x00);
        self.emit32(0); // mov qword [r8], 0
        self.emit8(0x49);
        self.emit8(0xC7);
        self.emit8(0x40);
        self.emit8(0x08);
        self.emit32(0); // mov qword [r8 + 8], 0
        self.emit8(0x4D);
        self.emit8(0x85);
        self.emit8(0xDB);
        const ar_no_ovr3 = self.emitJccReloc(0x5, .code_offset, 0, 0);
        self.movRegReg(11, 8);

        const ar_next_pos = self.code_len;
        self.relocs[ar_next_from_empty].target_id = ar_next_pos;
        self.relocs[ar_jmp_next].target_id = ar_next_pos;
        self.relocs[ar_not_freed].target_id = ar_next_pos;
        self.relocs[ar_no_ovr1].target_id = ar_next_pos;
        self.relocs[ar_no_ovr2].target_id = ar_next_pos;
        self.relocs[ar_no_ovr3].target_id = ar_next_pos;
        self.emitAluRegImm32(0, 8, 16); // add r8, 16
        self.emit8(0x48);
        self.emit8(0xFF);
        self.emit8(0xC9); // dec rcx
        _ = self.emitJccReloc(0x5, .code_offset, ar_scan_loop, 0); // jnz

        self.relocs[ar_scan_done].target_id = self.code_len;
        self.mov64imm(10, DATA_VADDR);
        self.emit8(0x4D);
        self.emit8(0x85);
        self.emit8(0xDB); // test r11, r11
        const ar_append = self.emitJccReloc(0x4, .code_offset, 0, 0);
        self.emit8(0x49);
        self.emit8(0x89);
        self.emit8(0x3B); // mov [r11], rdi
        self.emit8(0x49);
        self.emit8(0x89);
        self.emit8(0x53);
        self.emit8(0x08); // mov [r11 + 8], rdx
        const ar_unlock = self.emitJmpReloc(.code_offset, 0, 0);

        self.relocs[ar_append].target_id = self.code_len;
        self.emit8(0x49);
        self.emit8(0x8B);
        self.emit8(0x8A);
        self.emit32(0x98); // mov rcx, [r10 + 0x98]
        self.emitCmpRegImm32(1, @intCast(REGION_DIR_CAP));
        const ar_full = self.emitJccReloc(0x3, .code_offset, 0, 0); // jae
        self.movRegReg(8, 1);
        self.emit8(0x49);
        self.emit8(0xC1);
        self.emit8(0xE0);
        self.emit8(4); // shl r8, 4
        self.mov64imm(11, DATA_VADDR + 0x100);
        self.emit8(0x4D);
        self.emit8(0x01);
        self.emit8(0xD8); // add r8, r11
        self.emit8(0x49);
        self.emit8(0x89);
        self.emit8(0x38); // mov [r8], rdi
        self.emit8(0x49);
        self.emit8(0x89);
        self.emit8(0x50);
        self.emit8(0x08); // mov [r8 + 8], rdx
        self.emit8(0x48);
        self.emit8(0xFF);
        self.emit8(0xC1); // inc rcx
        self.emit8(0x49);
        self.emit8(0x89);
        self.emit8(0x8A);
        self.emit32(0x98); // mov [r10 + 0x98], rcx
        const ar_unlock2 = self.emitJmpReloc(.code_offset, 0, 0);

        // Full fallback: reuse a FREED_MMAP slot via free_ring_cursor [r10 + 0xB0]
        self.relocs[ar_full].target_id = self.code_len;
        self.emit8(0x49);
        self.emit8(0x8B);
        self.emit8(0x8A);
        self.emit32(0xB0); // rcx = cursor
        self.mov64imm(11, REGION_DIR_CAP);
        const ar_full_loop = self.code_len;
        self.emit8(0x4C);
        self.emit8(0x39);
        self.emit8(0xD9); // cmp rcx, r11
        const ar_wrap = self.emitJccReloc(0x2, .code_offset, 0, 0); // jb
        self.xorReg(1, 1);
        self.relocs[ar_wrap].target_id = self.code_len;
        self.movRegReg(8, 1);
        self.emit8(0x49);
        self.emit8(0xC1);
        self.emit8(0xE0);
        self.emit8(4); // shl r8, 4
        self.mov64imm(0, DATA_VADDR + 0x100);
        self.emit8(0x49);
        self.emit8(0x01);
        self.emit8(0xC0); // add r8, rax
        self.emit8(0x49);
        self.emit8(0x8B);
        self.emit8(0x40);
        self.emit8(0x08); // rax = [r8 + 8]
        self.emit8(0x48);
        self.emit8(0xC1);
        self.emit8(0xE8);
        self.emit8(62);
        self.emitCmpRegImm32(0, 2);
        const ar_found_reclaim = self.emitJccReloc(0x4, .code_offset, 0, 0);
        self.emit8(0x48);
        self.emit8(0xFF);
        self.emit8(0xC1);
        self.emit8(0x49);
        self.emit8(0xFF);
        self.emit8(0xCB); // dec r11
        _ = self.emitJccReloc(0x5, .code_offset, ar_full_loop, 0);
        const ar_unlock3 = self.emitJmpReloc(.code_offset, 0, 0);
        self.relocs[ar_found_reclaim].target_id = self.code_len;
        self.emit8(0x49);
        self.emit8(0x89);
        self.emit8(0x38); // [r8] = rdi
        self.emit8(0x49);
        self.emit8(0x89);
        self.emit8(0x50);
        self.emit8(0x08); // [r8 + 8] = rdx
        self.emit8(0x48);
        self.emit8(0xFF);
        self.emit8(0xC1);
        self.emit8(0x49);
        self.emit8(0x89);
        self.emit8(0x8A);
        self.emit32(0xB0);

        const ar_unlock_pos = self.code_len;
        self.relocs[ar_unlock].target_id = ar_unlock_pos;
        self.relocs[ar_unlock2].target_id = ar_unlock_pos;
        self.relocs[ar_unlock3].target_id = ar_unlock_pos;
        self.emit8(0x49);
        self.emit8(0xC7);
        self.emit8(0x82);
        self.emit32(0xA8);
        self.emit32(0); // mov qword [r10 + 0xA8], 0
        self.emit8(0xC3);

        // ── __lir_chk_heap{1,4,8}: stack arg [rsp+8]=ptr, preserves ALL GPRs ──
        self.chk_heap1_offset = self.code_len;
        self.pushReg(0);
        self.emit8(0xB8);
        self.emit32(1);
        const chk_j1 = self.emitJmpReloc(.code_offset, 0, 0);

        self.chk_heap4_offset = self.code_len;
        self.pushReg(0);
        self.emit8(0xB8);
        self.emit32(4);
        const chk_j4 = self.emitJmpReloc(.code_offset, 0, 0);

        self.chk_heap8_offset = self.code_len;
        self.pushReg(0);
        self.emit8(0xB8);
        self.emit32(8);
        const chk_j8 = self.emitJmpReloc(.code_offset, 0, 0);

        // __lir_chk_ptr_n: stack [rsp+8]=ptr, [rsp+16]=len; preserves ALL GPRs
        self.chk_ptr_n_offset = self.code_len;
        self.pushReg(0); // [rsp+0]=saved_rax, [rsp+8]=ret, [rsp+16]=ptr, [rsp+24]=len
        self.emit8(0x48);
        self.emit8(0x8B);
        self.emit8(0x44);
        self.emit8(0x24);
        self.emit8(24); // mov rax, [rsp + 24] (len)
        self.emit8(0x48);
        self.emit8(0x85);
        self.emit8(0xC0); // test rax, rax
        const cpn_zero = self.emitJccReloc(0x4, .code_offset, 0, 0); // jz .ok_rax
        const cpn_neg = self.emitJccReloc(0x8, .code_offset, 0, 0); // js .trap
        self.pushReg(11); // [rsp+0]=saved_r11, [rsp+8]=saved_rax, [rsp+16]=ret, [rsp+24]=ptr, [rsp+32]=len
        self.emit8(0x4C);
        self.emit8(0x8B);
        self.emit8(0x5C);
        self.emit8(0x24);
        self.emit8(24); // mov r11, [rsp + 24] (ptr)
        self.emitCmpRegImm32(11, 4096);
        const cpn_lo = self.emitJccReloc(0x2, .code_offset, 0, 0); // jb .trap
        self.emit8(0x4D);
        self.emit8(0x85);
        self.emit8(0xDB); // test r11, r11
        const cpn_hi = self.emitJccReloc(0x8, .code_offset, 0, 0); // js .trap
        self.pushReg(1); // save rcx
        self.mov64imm(1, 0x0000_7FFF_FFFF_FFFF);
        self.emit8(0x4C);
        self.emit8(0x29);
        self.emit8(0xD9); // sub rcx, r11 (avail = 0x7FFFFFFFFFFF - ptr)
        const cpn_ovf1 = self.emitJccReloc(0x2, .code_offset, 0, 0); // jb .trap
        self.emit8(0x48);
        self.emit8(0x39);
        self.emit8(0xC1); // cmp rcx, rax (avail >= len)
        const cpn_ovf2 = self.emitJccReloc(0x2, .code_offset, 0, 0); // jb .trap
        self.popReg(1);
        self.emitCmpRegAbs(11, @intCast(DATA_VADDR + 0x88)); // heap_min
        const cpn_nonheap1 = self.emitJccReloc(0x2, .code_offset, 0, 0); // jb .ok_r11
        self.emitCmpRegAbs(11, @intCast(DATA_VADDR + 0x90)); // heap_max
        const cpn_nonheap2 = self.emitJccReloc(0x3, .code_offset, 0, 0); // jae .ok_r11
        self.popReg(11);
        const cpn_go_common = self.emitJmpReloc(.code_offset, 0, 0);
        const cpn_ok_r11_pos = self.code_len;
        self.relocs[cpn_nonheap1].target_id = cpn_ok_r11_pos;
        self.relocs[cpn_nonheap2].target_id = cpn_ok_r11_pos;
        self.popReg(11);
        const cpn_ok_rax_pos = self.code_len;
        self.relocs[cpn_zero].target_id = cpn_ok_rax_pos;
        self.popReg(0);
        self.emit8(0xC3);
        const cpn_trap_pos = self.code_len;
        self.relocs[cpn_neg].target_id = cpn_trap_pos;
        self.relocs[cpn_lo].target_id = cpn_trap_pos;
        self.relocs[cpn_hi].target_id = cpn_trap_pos;
        self.relocs[cpn_ovf1].target_id = cpn_trap_pos;
        self.relocs[cpn_ovf2].target_id = cpn_trap_pos;
        self.emit8(0x0F);
        self.emit8(0x0B); // ud2

        const chk_common = self.code_len;
        self.relocs[chk_j1].target_id = chk_common;
        self.relocs[chk_j4].target_id = chk_common;
        self.relocs[chk_j8].target_id = chk_common;
        self.relocs[cpn_go_common].target_id = chk_common;
        self.pushReg(0); // [rsp+0]=access_sz, [rsp+8]=saved_rax, [rsp+16]=ret, [rsp+24]=ptr
        self.pushReg(1);
        self.pushReg(2);
        self.pushReg(6);
        self.pushReg(7);
        self.pushReg(8);
        self.pushReg(9);
        self.pushReg(10);
        self.pushReg(11);
        // 8 more pushes = 64B -> [rsp+64]=access_sz, [rsp+72]=saved_rax, [rsp+80]=ret, [rsp+88]=ptr
        self.emit8(0x48);
        self.emit8(0x8B);
        self.emit8(0x7C);
        self.emit8(0x24);
        self.emit8(88); // mov rdi, [rsp + 88]
        self.mov64imm(1, DATA_VADDR);
        self.emit8(0x4C);
        self.emit8(0x8B);
        self.emit8(0x81);
        self.emit32(0x98); // mov r8, [rcx + 0x98] (region_count)
        self.emit8(0x4D);
        self.emit8(0x85);
        self.emit8(0xC0); // test r8, r8
        const chk_done_empty = self.emitJccReloc(0x4, .code_offset, 0, 0);
        self.mov64imm(6, DATA_VADDR + 0x100);

        const chk_loop = self.code_len;
        self.emit8(0x4C);
        self.emit8(0x8B);
        self.emit8(0x0E); // mov r9, [rsi] (base)
        self.emit8(0x4D);
        self.emit8(0x85);
        self.emit8(0xC9); // test r9, r9
        const chk_skip0 = self.emitJccReloc(0x4, .code_offset, 0, 0);
        self.emit8(0x4C);
        self.emit8(0x8B);
        self.emit8(0x56);
        self.emit8(0x08); // mov r10, [rsi + 8] (word1)
        self.movRegReg(2, 10);
        self.emit8(0x48);
        self.emit8(0xC1);
        self.emit8(0xEA);
        self.emit8(62); // shr rdx, 62 (kind)
        self.mov64imm(0, 0x0000_FFFF_FFFF_FFFF);
        self.emit8(0x49);
        self.emit8(0x21);
        self.emit8(0xC2); // and r10, rax (end)
        self.emit8(0x4C);
        self.emit8(0x39);
        self.emit8(0xCF); // cmp rdi, r9
        const chk_skip1 = self.emitJccReloc(0x2, .code_offset, 0, 0); // jb
        self.emit8(0x4C);
        self.emit8(0x39);
        self.emit8(0xD7); // cmp rdi, r10
        const chk_skip2 = self.emitJccReloc(0x3, .code_offset, 0, 0); // jae

        // Region matched! kind: 0=SLAB, 1=LIVE_MMAP, 2=FREED_MMAP
        self.emitCmpRegImm32(2, 2);
        const chk_trap_freed = self.emitJccReloc(0x4, .code_offset, 0, 0); // je trap (UAF!)
        self.emitCmpRegImm32(2, 1);
        const chk_is_slab = self.emitJccReloc(0x5, .code_offset, 0, 0); // jne is_slab

        // Live large mmap: [r9+8]=req_size, user range [r9+16 .. r9+16+req_size)
        self.emit8(0x49);
        self.emit8(0x8D);
        self.emit8(0x41);
        self.emit8(16); // lea rax, [r9 + 16]
        self.emit8(0x48);
        self.emit8(0x39);
        self.emit8(0xC7); // cmp rdi, rax
        const chk_trap_mmap_hdr = self.emitJccReloc(0x2, .code_offset, 0, 0); // jb trap
        self.emit8(0x49);
        self.emit8(0x8B);
        self.emit8(0x41);
        self.emit8(0x08); // mov rax, [r9 + 8] (req_size)
        self.emit8(0x49);
        self.emit8(0x8D);
        self.emit8(0x4C);
        self.emit8(0x01);
        self.emit8(16); // lea rcx, [r9 + rax + 16] (user_end)
        self.emit8(0x48);
        self.emit8(0x8B);
        self.emit8(0x44);
        self.emit8(0x24);
        self.emit8(64); // mov rax, [rsp + 64] (access_sz)
        self.movRegReg(2, 1); // rdx = user_end
        self.emit8(0x48);
        self.emit8(0x29);
        self.emit8(0xFA); // sub rdx, rdi (avail = user_end - ptr)
        const chk_trap_mmap_oob1 = self.emitJccReloc(0x2, .code_offset, 0, 0); // jb trap
        self.emit8(0x48);
        self.emit8(0x39);
        self.emit8(0xC2); // cmp rdx, rax (avail >= access_sz)
        const chk_trap_mmap_oob = self.emitJccReloc(0x2, .code_offset, 0, 0); // jb trap (OOB!)
        const chk_done_mmap = self.emitJmpReloc(.code_offset, 0, 0);

        // Live slab: find chunk_start in bitmap [r9 + 0xFF000]
        self.relocs[chk_is_slab].target_id = self.code_len;
        self.movRegReg(0, 7);
        self.emit8(0x4C);
        self.emit8(0x29);
        self.emit8(0xC8); // sub rax, r9 (off)
        self.emitCmpRegImm32(0, @intCast(SLAB_PAYLOAD_END));
        const chk_trap_bmap = self.emitJccReloc(0x3, .code_offset, 0, 0); // jae trap
        self.movRegReg(2, 0);
        self.emit8(0x48);
        self.emit8(0xC1);
        self.emit8(0xEA);
        self.emit8(5); // shr rdx, 5 (slot)
        self.movRegReg(10, 9);
        self.emitAluRegImm32(0, 10, @intCast(SLAB_PAYLOAD_END)); // r10 = bitmap_ptr
        self.movRegReg(0, 2);
        self.emit8(0x48);
        self.emit8(0xC1);
        self.emit8(0xE8);
        self.emit8(6); // shr rax, 6 (word_idx)
        self.movRegReg(1, 2);
        self.emitAluRegImm32(4, 1, 63); // and rcx, 63 (bit_idx)
        self.emit8(0x48);
        self.emit8(0xF7);
        self.emit8(0xD9); // neg rcx
        self.emitAluRegImm32(0, 1, 63); // add rcx, 63 (cl = 63 - bit_idx)
        self.mov64imm(11, 0xFFFFFFFFFFFFFFFF);
        self.emit8(0x49);
        self.emit8(0xD3);
        self.emit8(0xEB); // shr r11, cl
        self.emit8(0x4D);
        self.emit8(0x23);
        self.emit8(0x1C);
        self.emit8(0xC2); // and r11, [r10 + rax*8]
        const chk_found_word = self.emitJccReloc(0x5, .code_offset, 0, 0); // jnz

        const chk_bscan = self.code_len;
        self.emit8(0x48);
        self.emit8(0x85);
        self.emit8(0xC0); // test rax, rax
        const chk_trap_uninit = self.emitJccReloc(0x4, .code_offset, 0, 0); // jz trap
        self.emit8(0x48);
        self.emit8(0xFF);
        self.emit8(0xC8); // dec rax
        self.emit8(0x4D);
        self.emit8(0x8B);
        self.emit8(0x1C);
        self.emit8(0xC2); // mov r11, [r10 + rax*8]
        self.emit8(0x4D);
        self.emit8(0x85);
        self.emit8(0xDB); // test r11, r11
        _ = self.emitJccReloc(0x4, .code_offset, chk_bscan, 0); // jz

        self.relocs[chk_found_word].target_id = self.code_len;
        self.emit8(0x49);
        self.emit8(0x0F);
        self.emit8(0xBD);
        self.emit8(0xD3); // bsr rdx, r11
        self.emit8(0x48);
        self.emit8(0xC1);
        self.emit8(0xE0);
        self.emit8(6); // shl rax, 6
        self.emit8(0x48);
        self.emit8(0x01);
        self.emit8(0xD0); // add rax, rdx (found_slot)
        self.emit8(0x48);
        self.emit8(0xC1);
        self.emit8(0xE0);
        self.emit8(5); // shl rax, 5 (chunk offset)
        self.emit8(0x49);
        self.emit8(0x8D);
        self.emit8(0x14);
        self.emit8(0x01); // lea rdx, [r9 + rax] (chunk_base)

        // Verify live slab cookie ^ heap_secret and exact [chunk+16 .. chunk+16+req_size)
        self.mov64imm(9, DATA_VADDR);
        self.emit8(0x4D);
        self.emit8(0x8B);
        self.emit8(0x49);
        self.emit8(0x70); // mov r9, [r9 + 0x70] (heap_secret)
        self.emit8(0x48);
        self.emit8(0x8B);
        self.emit8(0x02); // mov rax, [rdx]
        self.emit8(0x4C);
        self.emit8(0x31);
        self.emit8(0xC8); // xor rax, r9
        self.emitAluRegImm32(4, 0, -8); // and rax, -8
        self.mov64imm(11, LIVE_SLAB_BASE);
        self.emit8(0x4C);
        self.emit8(0x39);
        self.emit8(0xD8); // cmp rax, r11
        const chk_trap_uaf = self.emitJccReloc(0x5, .code_offset, 0, 0); // jne trap (UAF!)

        self.emit8(0x4C);
        self.emit8(0x8D);
        self.emit8(0x4A);
        self.emit8(16); // lea r9, [rdx + 16] (payload_start)
        self.movRegReg(10, 9); // r10 = payload_start (for cache update)
        self.emit8(0x4C);
        self.emit8(0x39);
        self.emit8(0xCF); // cmp rdi, r9
        const chk_trap_hdr = self.emitJccReloc(0x2, .code_offset, 0, 0); // jb trap
        self.emit8(0x48);
        self.emit8(0x8B);
        self.emit8(0x42);
        self.emit8(0x08); // mov rax, [rdx + 8] (req_size)
        self.emit8(0x49);
        self.emit8(0x01);
        self.emit8(0xC1); // add r9, rax (payload_end)
        self.emit8(0x48);
        self.emit8(0x8B);
        self.emit8(0x44);
        self.emit8(0x24);
        self.emit8(64); // mov rax, [rsp + 64] (access_sz)
        self.movRegReg(2, 9); // rdx = payload_end
        self.emit8(0x48);
        self.emit8(0x29);
        self.emit8(0xFA); // sub rdx, rdi (avail = payload_end - ptr)
        const chk_trap_oob1 = self.emitJccReloc(0x2, .code_offset, 0, 0); // jb trap
        self.emit8(0x48);
        self.emit8(0x39);
        self.emit8(0xC2); // cmp rdx, rax (avail >= access_sz)
        const chk_trap_oob = self.emitJccReloc(0x2, .code_offset, 0, 0); // jb trap (OOB!)
        const chk_cache_slab = self.emitJmpReloc(.code_offset, 0, 0);

        const chk_next_pos = self.code_len;
        self.relocs[chk_skip0].target_id = chk_next_pos;
        self.relocs[chk_skip1].target_id = chk_next_pos;
        self.relocs[chk_skip2].target_id = chk_next_pos;
        self.emitAluRegImm32(0, 6, 16); // add rsi, 16
        self.emit8(0x49);
        self.emit8(0xFF);
        self.emit8(0xC8); // dec r8
        _ = self.emitJccReloc(0x5, .code_offset, chk_loop, 0); // jnz

        const chk_done_empty_pos = self.code_len;
        self.relocs[chk_done_empty].target_id = chk_done_empty_pos;
        const chk_done_skip = self.emitJmpReloc(.code_offset, 0, 0);

        // Cache update on live heap check hit (r10=payload_start, r9=payload_end for slab; mmap sets r10,r9 here)
        self.relocs[chk_done_mmap].target_id = self.code_len;
        self.emit8(0x4D);
        self.emit8(0x8D);
        self.emit8(0x51);
        self.emit8(16); // lea r10, [r9 + 16] (payload_start)
        self.movRegReg(9, 1); // r9 = rcx (payload_end)
        self.relocs[chk_cache_slab].target_id = self.code_len;
        self.mov64imm(0, DATA_VADDR);
        self.emit8(0x48);
        self.emit8(0x83);
        self.emit8(0xB8);
        self.emit32(0xA0);
        self.emit8(0); // cmp qword [rax + 0xA0], 0 (is_multithreaded)
        const chk_skip_cache = self.emitJccReloc(0x5, .code_offset, 0, 0); // jne
        // FIFO shift e0->e1->e2->e3, then install the freshly verified chunk in
        // e0 (rax = DATA_VADDR, r10 = payload_start, r9 = payload_end). This is
        // the 4-entry inline chunk cache: every entry holds an exactly-verified
        // live chunk [start, end-8], free invalidates all four, and the install
        // is still gated on single-threaded mode, so the security guarantee is
        // identical to the old single-entry cache -- only the hit rate changes.
        // r11 is dead here: its caller value is restored by the epilogue pops.
        self.emitMemLoadDisp(11, 0, 0xE0); // e3 = e2
        self.emitMemStoreDisp(0, 11, 0xF0);
        self.emitMemLoadDisp(11, 0, 0xE8);
        self.emitMemStoreDisp(0, 11, 0xF8);
        self.emitMemLoadDisp(11, 0, 0xD0); // e2 = e1
        self.emitMemStoreDisp(0, 11, 0xE0);
        self.emitMemLoadDisp(11, 0, 0xD8);
        self.emitMemStoreDisp(0, 11, 0xE8);
        self.emitMemLoadDisp(11, 0, 0xC0); // e1 = e0
        self.emitMemStoreDisp(0, 11, 0xD0);
        self.emitMemLoadDisp(11, 0, 0xC8);
        self.emitMemStoreDisp(0, 11, 0xD8);
        self.emitMemStoreDisp(0, 10, 0xC0); // e0 = new chunk (start, end-8)
        self.emitMemStoreDisp(0, 9, 0xC8);

        const chk_done_pos = self.code_len;
        self.relocs[chk_done_skip].target_id = chk_done_pos;
        self.relocs[chk_skip_cache].target_id = chk_done_pos;
        self.popReg(11);
        self.popReg(10);
        self.popReg(9);
        self.popReg(8);
        self.popReg(7);
        self.popReg(6);
        self.popReg(2);
        self.popReg(1);
        self.addRspImm(8); // discard access_sz
        self.popReg(0);
        self.emit8(0xC3);

        const chk_trap_pos = self.code_len;
        self.relocs[chk_trap_freed].target_id = chk_trap_pos;
        self.relocs[chk_trap_mmap_hdr].target_id = chk_trap_pos;
        self.relocs[chk_trap_mmap_oob1].target_id = chk_trap_pos;
        self.relocs[chk_trap_mmap_oob].target_id = chk_trap_pos;
        self.relocs[chk_trap_bmap].target_id = chk_trap_pos;
        self.relocs[chk_trap_uninit].target_id = chk_trap_pos;
        self.relocs[chk_trap_uaf].target_id = chk_trap_pos;
        self.relocs[chk_trap_hdr].target_id = chk_trap_pos;
        self.relocs[chk_trap_oob1].target_id = chk_trap_pos;
        self.relocs[chk_trap_oob].target_id = chk_trap_pos;
        self.emit8(0x0F);
        self.emit8(0x0B); // ud2

        // ── __lir_malloc(rdi = req_size) -> rax = ptr (or 0 on invalid/OOM) ──
        self.malloc_offset = self.code_len;
        // Reject negative or overflow-inducing sizes (> 0x7FFF_FFFF_0000 unsigned)
        self.mov64imm(11, 0x7FFF_FFFF_0000);
        self.emit8(0x4C);
        self.emit8(0x39);
        self.emit8(0xDF); // cmp rdi, r11
        const m_too_big = self.emitJccReloc(0x7, .code_offset, 0, 0); // ja

        // r9 = exact user req_size (saved for trailing overflow canary placement)
        self.emit8(0x49);
        self.emit8(0x89);
        self.emit8(0xF9); // mov r9, rdi
        // rsi = max(req_size, 1) + 24 (16B header + payload + 8B trailing overflow canary)
        self.emit8(0x48);
        self.emit8(0x89);
        self.emit8(0xFE); // mov rsi, rdi
        self.emit8(0x48);
        self.emit8(0x85);
        self.emit8(0xF6); // test rsi, rsi
        self.emit8(0x75);
        self.emit8(0x05); // jnz +5
        self.emit8(0xBE);
        self.emit32(1); // mov esi, 1
        self.emitLeaRegDisp(6, 6, 24);
        // cmp rsi, 4096; ja large_mmap
        self.emitCmpRegImm32(6, 4096);
        const large_jcc = self.emitJccReloc(0x7, .code_offset, 0, 0);

        // O(1) size class via bsr: rsi in 25..4096 -> rcx in 0..7, rdx = 32 << rcx
        self.xorReg(1, 1);
        self.mov64imm(2, 32);
        self.emitCmpRegImm32(6, 32);
        const cls_done = self.emitJccReloc(0x6, .code_offset, 0, 0); // jbe
        self.emitLeaRegDisp(0, 6, -1); // rax = rsi - 1
        self.emit8(0x48);
        self.emit8(0x0F);
        self.emit8(0xBD);
        self.emit8(0xC8); // bsr rcx, rax
        self.emitAluRegImm32(5, 1, 4); // sub rcx, 4
        self.emit8(0x48);
        self.emit8(0xD3);
        self.emit8(0xE2); // shl rdx, cl
        self.relocs[cls_done].target_id = self.code_len;

        // Acquire spinlock on [DATA_VADDR + 0x10] only when multithreaded ([r10 + 0xA0] != 0)
        self.mov64imm(10, DATA_VADDR);
        self.emit8(0x49);
        self.emit8(0x83);
        self.emit8(0xBA);
        self.emit32(0xA0);
        self.emit8(0); // cmp qword [r10 + 0xA0], 0
        const m_skip_lock = self.emitJccReloc(0x4, .code_offset, 0, 0);
        const lock_spin = self.code_len;
        self.emit8(0xB8);
        self.emit32(1); // mov eax, 1
        self.emit8(0x41);
        self.emit8(0x87);
        self.emit8(0x42);
        self.emit8(0x10); // xchg eax, [r10 + 0x10]
        self.emit8(0x85);
        self.emit8(0xC0); // test eax, eax
        const got_lock = self.emitJccReloc(0x4, .code_offset, 0, 0);
        self.emit8(0xF3);
        self.emit8(0x90); // pause
        _ = self.emitJmpReloc(.code_offset, lock_spin, 0);
        self.relocs[got_lock].target_id = self.code_len;
        self.relocs[m_skip_lock].target_id = self.code_len;

        // Pop free_heads[rcx] = [r10 + rcx*8 + 0x28]
        self.emit8(0x49);
        self.emit8(0x8B);
        self.emit8(0x44);
        self.emit8(0xCA);
        self.emit8(0x28);
        self.emit8(0x48);
        self.emit8(0x85);
        self.emit8(0xC0); // test rax, rax
        const carve_slab = self.emitJccReloc(0x4, .code_offset, 0, 0);
        // Freelist next link is stored at [rax + 8] so [rax + 0] preserves FREE_COOKIE
        self.emit8(0x4C);
        self.emit8(0x8B);
        self.emit8(0x40);
        self.emit8(0x08); // mov r8, [rax + 8]
        self.emit8(0x4D);
        self.emit8(0x89);
        self.emit8(0x44);
        self.emit8(0xCA);
        self.emit8(0x28);
        const to_unlock = self.emitJmpReloc(.code_offset, 0, 0);

        // Carve from active 1 MiB slab ([r10+0x20] = slab_base + SLAB_PAYLOAD_END)
        self.relocs[carve_slab].target_id = self.code_len;
        self.emit8(0x49);
        self.emit8(0x8B);
        self.emit8(0x42);
        self.emit8(0x18); // rax = slab_cur
        self.emit8(0x4C);
        self.emit8(0x8D);
        self.emit8(0x04);
        self.emit8(0x10); // r8 = rax + rdx
        self.emit8(0x4D);
        self.emit8(0x3B);
        self.emit8(0x42);
        self.emit8(0x20); // cmp r8, slab_end
        const slab_ok = self.emitJccReloc(0x6, .code_offset, 0, 0); // jbe

        // Refill 1 MiB slab via sys_mmap(0, 0x100000, 3, 0x22, -1, 0)
        self.pushReg(1);
        self.pushReg(2);
        self.pushReg(9);
        self.pushReg(10);
        self.xorReg(7, 7);
        self.mov64imm(6, 0x100000);
        self.mov64imm(2, 3);
        self.mov64imm(10, 0x22);
        self.mov64imm(8, 0xFFFFFFFFFFFFFFFF);
        self.xorReg(9, 9);
        self.mov64imm(0, 9);
        self.syscallInst();
        self.popReg(10);
        self.popReg(9);
        self.popReg(2);
        self.popReg(1);
        // Check sys_mmap -errno (> -4096 unsigned): unlock and return 0
        self.mov64imm(11, @bitCast(@as(i64, -4096)));
        self.emit8(0x4C);
        self.emit8(0x39);
        self.emit8(0xD8); // cmp rax, r11
        const slab_mmap_oom = self.emitJccReloc(0x7, .code_offset, 0, 0); // ja
        self.emit8(0x49);
        self.emit8(0x89);
        self.emit8(0x82);
        self.emit32(0x80); // mov [r10 + 0x80], rax (slab_cur_base)
        self.emit8(0x4C);
        self.emit8(0x8D);
        self.emit8(0x98);
        self.emit32(SLAB_PAYLOAD_END); // r11 = rax + SLAB_PAYLOAD_END
        self.emit8(0x4D);
        self.emit8(0x89);
        self.emit8(0x5A);
        self.emit8(0x20); // slab_end = r11
        // Register new slab region in region_dir (preserves rax, rcx, rdx, r9)
        self.pushReg(0);
        self.pushReg(1);
        self.pushReg(2);
        self.movRegReg(7, 0); // rdi = base
        self.mov64imm(6, 0x100000); // rsi = 1 MiB
        self.emit8(0x48);
        self.emit8(0x8D);
        self.emit8(0x14);
        self.emit8(0x37); // lea rdx, [rdi + rsi] (word1 = end, kind=0)
        self.emitCallReloc(.add_region_fn, 0);
        self.popReg(2);
        self.popReg(1);
        self.popReg(0);
        self.mov64imm(10, DATA_VADDR);
        self.emit8(0x4C);
        self.emit8(0x8D);
        self.emit8(0x04);
        self.emit8(0x10); // r8 = rax + rdx

        self.relocs[slab_ok].target_id = self.code_len;
        self.emit8(0x4D);
        self.emit8(0x89);
        self.emit8(0x42);
        self.emit8(0x18); // slab_cur = r8
        // Mark chunk start in slab's 4 KiB bitmap ([slab_cur_base + SLAB_PAYLOAD_END])
        self.emit8(0x4D);
        self.emit8(0x8B);
        self.emit8(0x82);
        self.emit32(0x80); // mov r8, [r10 + 0x80] (slab_cur_base)
        self.movRegReg(11, 0); // r11 = chunk
        self.emit8(0x4D);
        self.emit8(0x29);
        self.emit8(0xC3); // sub r11, r8 (off)
        self.emit8(0x49);
        self.emit8(0xC1);
        self.emit8(0xEB);
        self.emit8(5); // shr r11, 5 (slot)
        self.emitAluRegImm32(0, 8, @intCast(SLAB_PAYLOAD_END)); // r8 = bitmap_ptr
        self.emit8(0x4D);
        self.emit8(0x0F);
        self.emit8(0xAB);
        self.emit8(0x18); // bts qword ptr [r8], r11

        // Unlock & write CSPRNG-keyed slab header + exact req_size + trailing canary
        self.relocs[to_unlock].target_id = self.code_len;
        self.emit8(0x4D);
        self.emit8(0x8B);
        self.emit8(0x42);
        self.emit8(0x70); // mov r8, [r10 + 0x70] (heap_secret)
        self.mov64imm(11, LIVE_SLAB_BASE);
        self.emit8(0x4D);
        self.emit8(0x31);
        self.emit8(0xC3); // xor r11, r8
        self.emit8(0x49);
        self.emit8(0x09);
        self.emit8(0xCB); // or r11, rcx
        self.emit8(0x4C);
        self.emit8(0x89);
        self.emit8(0x18); // mov [rax], r11
        self.emit8(0x4C);
        self.emit8(0x89);
        self.emit8(0x48);
        self.emit8(0x08); // mov [rax + 8], r9 (req_size)
        self.emit8(0x41);
        self.emit8(0xC7);
        self.emit8(0x42);
        self.emit8(0x10);
        self.emit32(0); // unlock spinlock
        self.xorReg(11, 11); // redzone canary = heap_secret ^ req_size (CSPRNG-keyed; the old fixed CANARY_SALT added no entropy)
        self.emit8(0x4D);
        self.emit8(0x31);
        self.emit8(0xC3); // xor r11, r8
        self.emit8(0x4D);
        self.emit8(0x31);
        self.emit8(0xCB); // xor r11, r9
        self.emit8(0x4E);
        self.emit8(0x89);
        self.emit8(0x5C);
        self.emit8(0x08);
        self.emit8(0x10); // mov [rax + r9 + 16], r11
        self.xorReg(8, 8);
        self.xorReg(11, 11);
        self.emit8(0x48);
        self.emit8(0x83);
        self.emit8(0xC0);
        self.emit8(0x10); // add rax, 16
        const m_slab_cache = self.emitJmpReloc(.code_offset, 0, 0);

        // Slab OOM: release spinlock and return 0
        self.relocs[slab_mmap_oom].target_id = self.code_len;
        self.emit8(0x41);
        self.emit8(0xC7);
        self.emit8(0x42);
        self.emit8(0x10);
        self.emit32(0);
        self.relocs[m_too_big].target_id = self.code_len;
        const m_oom_ret = self.code_len;
        self.xorReg(0, 0);
        self.emit8(0xC3);

        // Large mmap fallback (>4096): round rsi up to 4 KiB page boundary
        self.relocs[large_jcc].target_id = self.code_len;
        self.emitAluRegImm32(0, 6, 4095);
        self.emitAluRegImm32(4, 6, -4096);
        self.pushReg(6); // save mapped_size
        self.pushReg(9); // save exact req_size across sys_mmap
        self.xorReg(7, 7);
        self.mov64imm(2, 3);
        self.mov64imm(10, 0x22);
        self.mov64imm(8, 0xFFFFFFFFFFFFFFFF);
        self.xorReg(9, 9);
        self.mov64imm(0, 9);
        self.syscallInst();
        self.popReg(9); // r9 = exact req_size
        self.popReg(6); // rsi = mapped_size
        self.mov64imm(11, @bitCast(@as(i64, -4096)));
        self.emit8(0x4C);
        self.emit8(0x39);
        self.emit8(0xD8); // cmp rax, r11
        _ = self.emitJccReloc(0x7, .code_offset, m_oom_ret, 0); // ja m_oom_ret
        // Register live mmap region in region_dir: word1 = (1 << 62) | (rax + mapped_size)
        self.pushReg(0);
        self.movRegReg(7, 0); // rdi = base
        self.emit8(0x48);
        self.emit8(0x8D);
        self.emit8(0x14);
        self.emit8(0x37); // lea rdx, [rdi + rsi]
        self.mov64imm(11, @as(u64, 1) << 62);
        self.emit8(0x4C);
        self.emit8(0x09);
        self.emit8(0xDA); // or rdx, r11
        self.emitCallReloc(.add_region_fn, 0);
        self.popReg(0);
        self.mov64imm(10, DATA_VADDR);
        self.emit8(0x4D);
        self.emit8(0x8B);
        self.emit8(0x42);
        self.emit8(0x70); // mov r8, [r10 + 0x70]
        self.mov64imm(11, LIVE_MMAP_COOKIE);
        self.emit8(0x4D);
        self.emit8(0x31);
        self.emit8(0xC3); // xor r11, r8
        self.emit8(0x4C);
        self.emit8(0x89);
        self.emit8(0x18); // [rax] = heap_secret ^ LIVE_MMAP_COOKIE
        self.emit8(0x4C);
        self.emit8(0x89);
        self.emit8(0x48);
        self.emit8(0x08); // [rax + 8] = req_size
        self.xorReg(11, 11); // redzone canary = heap_secret ^ req_size (CSPRNG-keyed; the old fixed CANARY_SALT added no entropy)
        self.emit8(0x4D);
        self.emit8(0x31);
        self.emit8(0xC3); // xor r11, r8
        self.emit8(0x4D);
        self.emit8(0x31);
        self.emit8(0xCB); // xor r11, r9
        self.emit8(0x4E);
        self.emit8(0x89);
        self.emit8(0x5C);
        self.emit8(0x08);
        self.emit8(0x10); // mov [rax + r9 + 16], r11
        self.xorReg(8, 8);
        self.xorReg(11, 11);
        self.emit8(0x48);
        self.emit8(0x83);
        self.emit8(0xC0);
        self.emit8(0x10);
        self.mov64imm(10, DATA_VADDR);
        self.relocs[m_slab_cache].target_id = self.code_len;
        // Single-thread fast path: seed inline heap cache [0xC0..0xC8) for freshly allocated block
        self.emit8(0x49);
        self.emit8(0x83);
        self.emit8(0xBA);
        self.emit32(0xA0);
        self.emit8(0); // cmp qword [r10 + 0xA0], 0
        const m_skip_cache = self.emitJccReloc(0x5, .code_offset, 0, 0); // jne
        // FIFO shift e0->e1->e2->e3 (r10 = DATA_VADDR base, r11 = scratch), then
        // seed e0 with the freshly allocated block. With four entries a program
        // that mallocs up to four buffers up-front has them ALL cached before the
        // hot loops start, so those loops never fall into the full verifier. The
        // shift only touches r11 and memory; rax (chunk start) and r9 (req_size)
        // survive it. r11 is malloc's own scratch and is zeroed before return.
        self.emitMemLoadDisp(11, 10, 0xE0); // e3 = e2
        self.emitMemStoreDisp(10, 11, 0xF0);
        self.emitMemLoadDisp(11, 10, 0xE8);
        self.emitMemStoreDisp(10, 11, 0xF8);
        self.emitMemLoadDisp(11, 10, 0xD0); // e2 = e1
        self.emitMemStoreDisp(10, 11, 0xE0);
        self.emitMemLoadDisp(11, 10, 0xD8);
        self.emitMemStoreDisp(10, 11, 0xE8);
        self.emitMemLoadDisp(11, 10, 0xC0); // e1 = e0
        self.emitMemStoreDisp(10, 11, 0xD0);
        self.emitMemLoadDisp(11, 10, 0xC8);
        self.emitMemStoreDisp(10, 11, 0xD8);
        self.emitMemStoreDisp(10, 0, 0xC0); // e0.lo = chunk start (rax)
        self.emitLeaRegIdxScale(11, 0, 9, 0); // r11 = rax + r9
        // Store the chunk END minus the largest inline-checked access size (8),
        // so the hot path can test `ptr <= [0xC8]` with no lea, no scratch
        // register and no push/pop.
        self.emit8(0x49);
        self.emit8(0x83);
        self.emit8(0xEB);
        self.emit8(0x08); // sub r11, 8
        self.emitMemStoreDisp(10, 11, 0xC8); // e0.hi = end - 8
        self.xorReg(11, 11);
        self.relocs[m_skip_cache].target_id = self.code_len;
        self.emit8(0xC3);

        // ── __lir_free(rdi = ptr) ───────────────────────────────
        self.free_offset = self.code_len;
        self.emit8(0x48);
        self.emit8(0x85);
        self.emit8(0xFF); // test rdi, rdi
        const f_done0 = self.emitJccReloc(0x4, .code_offset, 0, 0);
        // Invalidate ALL FOUR inline chunk-cache entries immediately: a freed
        // chunk must never stay reachable through a cached fast-path hit. Each
        // entry becomes (lo = -1, hi = 0); no valid pointer satisfies `ptr >= -1`
        // (unsigned), so every entry misses into the verifier after a free.
        {
            const inv = [_]struct { off: u32, imm: u32 }{
                .{ .off = 0xC0, .imm = 0xFFFFFFFF }, .{ .off = 0xC8, .imm = 0 },
                .{ .off = 0xD0, .imm = 0xFFFFFFFF }, .{ .off = 0xD8, .imm = 0 },
                .{ .off = 0xE0, .imm = 0xFFFFFFFF }, .{ .off = 0xE8, .imm = 0 },
                .{ .off = 0xF0, .imm = 0xFFFFFFFF }, .{ .off = 0xF8, .imm = 0 },
            };
            for (inv) |e| {
                self.emit8(0x48);
                self.emit8(0xC7);
                self.emit8(0x04);
                self.emit8(0x25);
                self.emit32(@intCast(DATA_VADDR + e.off));
                self.emit32(e.imm);
            }
        }
        self.emitBasicPtrTrap(7);
        // Reject pointers outside [heap_min, heap_max) (e.g. stack/rodata pointers) without touching [ptr-16]
        self.emit8(0x48);
        self.emit8(0x3B);
        self.emit8(0x3C);
        self.emit8(0x25);
        self.emit32(@intCast(DATA_VADDR + 0x88)); // cmp rdi, [heap_min]
        const f_out_lo = self.emitJccReloc(0x2, .code_offset, 0, 0); // jb trap
        self.emit8(0x48);
        self.emit8(0x3B);
        self.emit8(0x3C);
        self.emit8(0x25);
        self.emit32(@intCast(DATA_VADDR + 0x90)); // cmp rdi, [heap_max]
        const f_out_hi = self.emitJccReloc(0x3, .code_offset, 0, 0); // jae trap
        // Require 16-byte alignment on user pointer (reject interior pointers)
        self.emit8(0xF7);
        self.emit8(0xC7);
        self.emit32(15); // test edi, 15
        const f_unaligned = self.emitJccReloc(0x5, .code_offset, 0, 0); // jnz trap
        self.emit8(0x48);
        self.emit8(0x83);
        self.emit8(0xEF);
        self.emit8(0x10); // sub rdi, 16
        self.mov64imm(10, DATA_VADDR);
        self.emit8(0x4D);
        self.emit8(0x8B);
        self.emit8(0x42);
        self.emit8(0x70); // mov r8, [r10 + 0x70] (heap_secret)
        self.emit8(0x48);
        self.emit8(0x8B);
        self.emit8(0x07); // mov rax, [rdi]
        self.mov64imm(11, LIVE_MMAP_COOKIE);
        self.emit8(0x4D);
        self.emit8(0x31);
        self.emit8(0xC3); // xor r11, r8
        self.emit8(0x4C);
        self.emit8(0x39);
        self.emit8(0xD8); // cmp rax, r11
        const f_munmap = self.emitJccReloc(0x4, .code_offset, 0, 0); // je
        self.mov64imm(11, LIVE_SLAB_BASE);
        self.emit8(0x4D);
        self.emit8(0x31);
        self.emit8(0xC3); // xor r11, r8
        self.emit8(0x4C);
        self.emit8(0x31);
        self.emit8(0xD8); // xor rax, r11
        self.emitCmpRegImm32(0, 7);
        const f_bad = self.emitJccReloc(0x7, .code_offset, 0, 0); // ja trap

        // Acquire spinlock when multithreaded and re-validate tag, size, and canary under lock
        self.emit8(0x49);
        self.emit8(0x83);
        self.emit8(0xBA);
        self.emit32(0xA0);
        self.emit8(0);
        const f_skip_lock = self.emitJccReloc(0x4, .code_offset, 0, 0);
        const flock = self.code_len;
        self.emit8(0xB8);
        self.emit32(1);
        self.emit8(0x41);
        self.emit8(0x87);
        self.emit8(0x42);
        self.emit8(0x10);
        self.emit8(0x85);
        self.emit8(0xC0);
        const fgot = self.emitJccReloc(0x4, .code_offset, 0, 0);
        self.emit8(0xF3);
        self.emit8(0x90);
        _ = self.emitJmpReloc(.code_offset, flock, 0);
        self.relocs[fgot].target_id = self.code_len;

        self.emit8(0x48);
        self.emit8(0x8B);
        self.emit8(0x07); // mov rax, [rdi]
        self.emit8(0x4C);
        self.emit8(0x31);
        self.emit8(0xD8); // xor rax, r11
        self.emitCmpRegImm32(0, 7);
        const f_locked_ok = self.emitJccReloc(0x6, .code_offset, 0, 0); // jbe
        const f_unlock_trap = self.code_len;
        self.emit8(0x41);
        self.emit8(0xC7);
        self.emit8(0x42);
        self.emit8(0x10);
        self.emit32(0); // unlock spinlock before trap
        const f_race_trap = self.emitJmpReloc(.code_offset, 0, 0);

        self.relocs[f_skip_lock].target_id = self.code_len;
        self.relocs[f_locked_ok].target_id = self.code_len;
        self.movRegReg(1, 0); // rcx = class (0..7)
        self.mov64imm(2, 32);
        self.emit8(0x48);
        self.emit8(0xD3);
        self.emit8(0xE2); // shl rdx, cl (chunk_size)
        self.emit8(0x4C);
        self.emit8(0x8B);
        self.emit8(0x4F);
        self.emit8(0x08); // mov r9, [rdi + 8] (req_size)
        self.emit8(0x4D);
        self.emit8(0x8D);
        self.emit8(0x59);
        self.emit8(0x18); // lea r11, [r9 + 24]
        self.emit8(0x49);
        self.emit8(0x39);
        self.emit8(0xD3); // cmp r11, rdx
        _ = self.emitJccReloc(0x7, .code_offset, f_unlock_trap, 0); // ja unlock_trap
        self.xorReg(11, 11); // expected redzone canary = heap_secret ^ req_size (must match the alloc path)
        self.emit8(0x4D);
        self.emit8(0x31);
        self.emit8(0xC3); // xor r11, r8
        self.emit8(0x4D);
        self.emit8(0x31);
        self.emit8(0xCB); // xor r11, r9
        self.emit8(0x4E);
        self.emit8(0x39);
        self.emit8(0x5C);
        self.emit8(0x0F);
        self.emit8(0x10); // cmp [rdi + r9 + 16], r11
        _ = self.emitJccReloc(0x5, .code_offset, f_unlock_trap, 0); // jne unlock_trap (heap buffer overflow detected!)

        // Poison header with secret FREE_COOKIE & fast zero-wipe payload + canary
        self.mov64imm(11, FREE_COOKIE);
        self.emit8(0x4D);
        self.emit8(0x31);
        self.emit8(0xC3); // xor r11, r8
        self.emit8(0x4C);
        self.emit8(0x89);
        self.emit8(0x1F); // mov [rdi], r11
        // Fast unrolled zeroing for 32B/64B chunks; rep stosq for >= 128B
        self.emit8(0x48);
        self.emit8(0xC7);
        self.emit8(0x47);
        self.emit8(16);
        self.emit32(0); // [rdi+16] = 0
        self.emit8(0x48);
        self.emit8(0xC7);
        self.emit8(0x47);
        self.emit8(24);
        self.emit32(0); // [rdi+24] = 0
        self.emitCmpRegImm32(2, 32);
        const f_wipe_done32 = self.emitJccReloc(0x6, .code_offset, 0, 0); // jbe
        self.emit8(0x48);
        self.emit8(0xC7);
        self.emit8(0x47);
        self.emit8(32);
        self.emit32(0);
        self.emit8(0x48);
        self.emit8(0xC7);
        self.emit8(0x47);
        self.emit8(40);
        self.emit32(0);
        self.emit8(0x48);
        self.emit8(0xC7);
        self.emit8(0x47);
        self.emit8(48);
        self.emit32(0);
        self.emit8(0x48);
        self.emit8(0xC7);
        self.emit8(0x47);
        self.emit8(56);
        self.emit32(0);
        self.emitCmpRegImm32(2, 64);
        const f_wipe_done64 = self.emitJccReloc(0x6, .code_offset, 0, 0); // jbe
        self.pushReg(1); // save class
        self.pushReg(7); // save chunk ptr
        self.emitLeaRegDisp(7, 7, 64); // rdi = payload + 48
        self.emitAluRegImm32(5, 2, 64); // sub rdx, 64
        self.emit8(0x48);
        self.emit8(0xC1);
        self.emit8(0xEA);
        self.emit8(3); // shr rdx, 3 (qword count)
        self.movRegReg(1, 2); // rcx = qword count
        self.emitByteZeroQwords(); // rep stosq
        self.popReg(7);
        self.popReg(1);
        self.relocs[f_wipe_done32].target_id = self.code_len;
        self.relocs[f_wipe_done64].target_id = self.code_len;
        self.emit8(0x4D);
        self.emit8(0x8B);
        self.emit8(0x44);
        self.emit8(0xCA);
        self.emit8(0x28); // r8 = free_heads[rcx]
        self.emit8(0x4C);
        self.emit8(0x89);
        self.emit8(0x47);
        self.emit8(0x08); // [rdi+8] = r8
        self.emit8(0x49);
        self.emit8(0x89);
        self.emit8(0x7C);
        self.emit8(0xCA);
        self.emit8(0x28); // free_heads[rcx] = rdi
        self.emit8(0x41);
        self.emit8(0xC7);
        self.emit8(0x42);
        self.emit8(0x10);
        self.emit32(0); // unlock
        self.xorReg(8, 8);
        self.xorReg(11, 11);
        self.relocs[f_done0].target_id = self.code_len;
        self.xorReg(0, 0);
        self.emit8(0xC3);

        self.relocs[f_munmap].target_id = self.code_len;
        self.emit8(0x4C);
        self.emit8(0x8B);
        self.emit8(0x4F);
        self.emit8(0x08); // mov r9, [rdi + 8] (req_size)
        self.mov64imm(11, 0x7FFF_FFFF_0000);
        self.emit8(0x4D);
        self.emit8(0x39);
        self.emit8(0xD9); // cmp r9, r11
        const f_mmap_big_trap = self.emitJccReloc(0x7, .code_offset, 0, 0); // ja trap
        self.xorReg(11, 11); // expected redzone canary = heap_secret ^ req_size (must match the alloc path)
        self.emit8(0x4D);
        self.emit8(0x31);
        self.emit8(0xC3); // xor r11, r8
        self.emit8(0x4D);
        self.emit8(0x31);
        self.emit8(0xCB); // xor r11, r9
        self.emit8(0x4E);
        self.emit8(0x39);
        self.emit8(0x5C);
        self.emit8(0x0F);
        self.emit8(0x10); // cmp [rdi + r9 + 16], r11
        const f_mmap_can_trap = self.emitJccReloc(0x5, .code_offset, 0, 0); // jne trap
        self.mov64imm(11, FREE_COOKIE);
        self.emit8(0x4D);
        self.emit8(0x31);
        self.emit8(0xC3); // xor r11, r8
        self.emit8(0x4C);
        self.emit8(0x89);
        self.emit8(0x1F); // poison before munmap
        self.emit8(0x49);
        self.emit8(0x8D);
        self.emit8(0xB1);
        self.emit32(4119); // lea rsi, [r9 + 24 + 4095]
        self.emitAluRegImm32(4, 6, -4096); // and rsi, -4096 (mapped_size)

        // Acquire region_lock [r10 + 0xA8] when multithreaded and mark LIVE_MMAP (kind=1) -> FREED_MMAP (kind=2)
        self.emit8(0x49);
        self.emit8(0x83);
        self.emit8(0xBA);
        self.emit32(0xA0);
        self.emit8(0); // cmp qword [r10 + 0xA0], 0
        const fm_skip_lock = self.emitJccReloc(0x4, .code_offset, 0, 0);
        const fm_spin = self.code_len;
        self.emit8(0xB8);
        self.emit32(1);
        self.emit8(0x41);
        self.emit8(0x87);
        self.emit8(0x82);
        self.emit32(0xA8); // xchg eax, [r10 + 0xA8]
        self.emit8(0x85);
        self.emit8(0xC0);
        const fm_got_lock = self.emitJccReloc(0x4, .code_offset, 0, 0);
        self.emit8(0xF3);
        self.emit8(0x90);
        _ = self.emitJmpReloc(.code_offset, fm_spin, 0);
        self.relocs[fm_got_lock].target_id = self.code_len;
        self.relocs[fm_skip_lock].target_id = self.code_len;

        self.emit8(0x49);
        self.emit8(0x8B);
        self.emit8(0x8A);
        self.emit32(0x98); // rcx = region_count
        self.mov64imm(8, DATA_VADDR + 0x100);
        self.emit8(0x48);
        self.emit8(0x85);
        self.emit8(0xC9);
        const fm_dir_done = self.emitJccReloc(0x4, .code_offset, 0, 0);
        const fm_dir_loop = self.code_len;
        self.emit8(0x49);
        self.emit8(0x39);
        self.emit8(0x38); // cmp [r8], rdi
        const fm_dir_next = self.emitJccReloc(0x5, .code_offset, 0, 0);
        self.emit8(0x49);
        self.emit8(0x8B);
        self.emit8(0x40);
        self.emit8(0x08); // mov rax, [r8 + 8]
        self.emit8(0x48);
        self.emit8(0xC1);
        self.emit8(0xE8);
        self.emit8(62); // shr rax, 62
        self.emitCmpRegImm32(0, 1); // only transition LIVE_MMAP (kind == 1)
        const fm_dir_next2 = self.emitJccReloc(0x5, .code_offset, 0, 0);
        self.emit8(0x48);
        self.emit8(0x8D);
        self.emit8(0x04);
        self.emit8(0x37); // lea rax, [rdi + rsi]
        self.mov64imm(11, @as(u64, 2) << 62);
        self.emit8(0x4C);
        self.emit8(0x09);
        self.emit8(0xD8); // or rax, r11
        self.emit8(0x49);
        self.emit8(0x89);
        self.emit8(0x40);
        self.emit8(0x08); // mov [r8 + 8], rax
        const fm_dir_found = self.emitJmpReloc(.code_offset, 0, 0);
        self.relocs[fm_dir_next].target_id = self.code_len;
        self.relocs[fm_dir_next2].target_id = self.code_len;
        self.emitAluRegImm32(0, 8, 16);
        self.emit8(0x48);
        self.emit8(0xFF);
        self.emit8(0xC9);
        _ = self.emitJccReloc(0x5, .code_offset, fm_dir_loop, 0);
        self.relocs[fm_dir_found].target_id = self.code_len;
        self.relocs[fm_dir_done].target_id = self.code_len;

        self.emit8(0x49);
        self.emit8(0xC7);
        self.emit8(0x82);
        self.emit32(0xA8);
        self.emit32(0); // release region_lock [r10 + 0xA8] = 0

        self.xorReg(8, 8);
        self.xorReg(11, 11);
        self.mov64imm(0, 11); // SYS_munmap
        self.syscallInst();
        self.xorReg(0, 0);
        self.emit8(0xC3);

        const f_trap_pos = self.code_len;
        self.relocs[f_out_lo].target_id = f_trap_pos;
        self.relocs[f_out_hi].target_id = f_trap_pos;
        self.relocs[f_unaligned].target_id = f_trap_pos;
        self.relocs[f_bad].target_id = f_trap_pos;
        self.relocs[f_race_trap].target_id = f_trap_pos;
        self.relocs[f_mmap_big_trap].target_id = f_trap_pos;
        self.relocs[f_mmap_can_trap].target_id = f_trap_pos;
        self.emit8(0x0F);
        self.emit8(0x0B); // ud2
    }

    /// `@register_region(base, len) -> 1|0`, as a C-ABI routine:
    /// `__lir_register_region(rdi = base, rsi = len) -> rax`.
    ///
    /// Registers `[base, base+len)` as a LIVE_MMAP region so that the pointer
    /// verifier accepts it. Without this, memory the process mapped itself -
    /// `io_uring` rings, a shard mapped straight off a file, shared memory -
    /// was invisible to every pointer check: the only ways to touch it were to
    /// disable checking or to round-trip it through `@malloc`, which copies.
    ///
    /// The whole directory protocol (region_lock, heap_min/heap_max widening,
    /// scanning out stale FREED entries, appending, and the free-ring reclaim)
    /// already lives in `__lir_add_region`, so this validates and delegates
    /// rather than reimplementing it. A second copy of that protocol is a
    /// second place for it to be wrong.
    ///
    /// Returns 1 when the range ends up in the directory, 0 for a range the
    /// directory cannot represent: null, empty, inverted, unaligned,
    /// overflowing the 63-bit address space, or a full directory.
    ///
    /// Clobbers: rax, rcx, rdx, rsi, r8, r10, r11 (the `__lir_add_region`
    /// contract), preserves rbx, r9 and r12..r15.
    fn emitRegisterRegionRoutine(self: *IRCodegen) void {
        self.register_region_offset = self.code_len;
        // Validation, all of it trapping-free: a bad region is a `0` return,
        // not a crash, because the caller is expected to handle it.
        self.emit8(0x48);
        self.emit8(0x85);
        self.emit8(0xFF); // test rdi, rdi
        const rr_null = self.emitJccReloc(0x4, .code_offset, 0, 0); // jz .fail
        self.emit8(0x48);
        self.emit8(0x85);
        self.emit8(0xF6); // test rsi, rsi
        const rr_empty = self.emitJccReloc(0x4, .code_offset, 0, 0); // jz .fail
        // Negative length: the sign bit means it cannot describe a range.
        self.emit8(0x48);
        self.emit8(0x85);
        self.emit8(0xF6);
        const rr_neg = self.emitJccReloc(0x8, .code_offset, 0, 0); // js .fail
        // The verifier does not require page alignment: an `@malloc` chunk
        // returns base % 4096 == 16, and those are registered. Demanding page
        // alignment here rejected every allocator pointer - measured, it was
        // the only reason `@register_region(@malloc(4096), 4096)` returned 0.
        // base + len must not overflow into the sign bit.
        self.emit8(0x48);
        self.emit8(0x8D);
        self.emit8(0x04);
        self.emit8(0x37); // lea rax, [rdi + rsi]
        const rr_ovf = self.emitJccReloc(0x8, .code_offset, 0, 0); // js .fail
        // rdx = word1 = (LIVE_MMAP << 62) | len, the same encoding
        // `__lir_add_region` is given by the mmap path.
        self.movRegReg(2, 6);
        self.mov64imm(11, @as(u64, 1) << 62);
        self.emit8(0x4C); // REX.W|R - without R this is `or rdx, rbx`
        self.emit8(0x09);
        self.emit8(0xDA); // or rdx, r11
        // `__lir_add_region` clobbers r10 as well as r11. r11 is the codegen's
        // reserved scratch, but r10 is NOT - it is the first entry of
        // ALL_ALLOC_REGS, so a live vreg can be sitting in it and the helper
        // will silently overwrite it with the data-page address.
        //
        // Measured: without the save, `@register_region` followed by a read of
        // the same buffer segfaults as soon as one `print` separates them,
        // while the read immediately after the call works (the allocator had
        // not needed r10 yet).
        //
        // Restore the caller's r10 rather than scrubbing it the way the
        // allocator helpers do: those are called when the caller's r10 is
        // dead, this one is not.
        // r10 is caller-saved-by-contract here (see isCallClobberingOp), so it
        // is scrubbed rather than preserved, exactly like __lir_free does.
        // `__lir_add_region` has already left it holding DATA_VADDR; zero it so
        // the next routine does not inherit a stale data-page pointer.
        self.emitCallReloc(.add_region_fn, 0);
        self.mov64imm(0, 1); // rax = 1
        self.emit8(0xC3); // ret

        // .fail: rax = 0
        const rr_fail_pos = self.code_len;
        self.relocs[rr_null].target_id = rr_fail_pos;
        self.relocs[rr_empty].target_id = rr_fail_pos;
        self.relocs[rr_neg].target_id = rr_fail_pos;
        self.relocs[rr_ovf].target_id = rr_fail_pos;
        self.xorReg(0, 0);
        self.emit8(0xC3);
    }

    /// `@unregister_region(base, len) -> 1|0`, as a C-ABI routine:
    /// `__lir_unregister_region(rdi = base, rsi = len) -> rax`.
    ///
    /// Marks the LIVE_MMAP entry for `base` as FREED_MMAP, which is exactly
    /// what `__lir_free` does to an mmap'd chunk, so a subsequent access traps
    /// and a later registration can reclaim the slot. `len` is accepted for
    /// signature symmetry; the entry is identified by `base` alone, because
    /// the directory is keyed by base and holding the caller to a
    /// byte-identical length would only add a way to miss.
    ///
    /// Invalidating the hot cache is what makes the unregistration take effect
    /// immediately: the four inline chunk-cache entries ([0xC0], [0xD0],
    /// [0xE0], [0xF0]) hold ranges, and a stale one would answer "inside a
    /// live chunk" for a pointer the caller has already unmapped. Setting the
    /// low bounds to -1 makes every entry miss, falling through to the full
    /// verifier, which sees FREED_MMAP and traps.
    fn emitUnregisterRegionRoutine(self: *IRCodegen) void {
        self.unregister_region_offset = self.code_len;
        // r10 is a live vreg register in the caller (ALL_ALLOC_REGS[0]); this
        // routine uses it as the data-page pointer, so save it on entry and
        // restore it on every exit path.
        // No r10 save: the op is in isCallClobberingOp, so the register
        // allocator never keeps a live vreg there across this routine.
        self.emit8(0x48);
        self.emit8(0x85);
        self.emit8(0xFF); // test rdi, rdi
        const ur_null = self.emitJccReloc(0x4, .code_offset, 0, 0); // jz .fail

        self.mov64imm(10, DATA_VADDR);
        // region_lock, only when multithreaded ([r10 + 0xA0] != 0).
        self.emit8(0x49);
        self.emit8(0x83);
        self.emit8(0xBA);
        self.emit32(0xA0);
        self.emit8(0); // cmp qword [r10 + 0xA0], 0
        const ur_skip_lock = self.emitJccReloc(0x4, .code_offset, 0, 0);
        const ur_spin = self.code_len;
        self.emit8(0xB8);
        self.emit32(1);
        self.emit8(0x41);
        self.emit8(0x87);
        self.emit8(0x82);
        self.emit32(0xA8); // xchg eax, [r10 + 0xA8]
        self.emit8(0x85);
        self.emit8(0xC0);
        const ur_got_lock = self.emitJccReloc(0x4, .code_offset, 0, 0);
        self.emit8(0xF3);
        self.emit8(0x90);
        _ = self.emitJmpReloc(.code_offset, ur_spin, 0);
        self.relocs[ur_got_lock].target_id = self.code_len;
        self.relocs[ur_skip_lock].target_id = self.code_len;

        self.emit8(0x49);
        self.emit8(0x8B);
        self.emit8(0x8A);
        self.emit32(0x98); // rcx = region_count
        self.mov64imm(8, DATA_VADDR + 0x100);
        self.emit8(0x48);
        self.emit8(0x85);
        self.emit8(0xC9); // test rcx, rcx
        const ur_dir_done = self.emitJccReloc(0x4, .code_offset, 0, 0);
        const ur_dir_loop = self.code_len;
        self.emit8(0x49);
        self.emit8(0x39);
        self.emit8(0x38); // cmp [r8], rdi
        const ur_dir_next = self.emitJccReloc(0x5, .code_offset, 0, 0);
        // Only transition a LIVE_MMAP (kind == 1) entry.
        self.emit8(0x49);
        self.emit8(0x8B);
        self.emit8(0x40);
        self.emit8(0x08); // mov rax, [r8 + 8]
        self.emit8(0x48);
        self.emit8(0xC1);
        self.emit8(0xE8);
        self.emit8(62); // shr rax, 62
        self.emitCmpRegImm32(0, 1);
        const ur_dir_next2 = self.emitJccReloc(0x5, .code_offset, 0, 0);
        // word1 = (FREED_MMAP << 62) | end
        self.emit8(0x48);
        self.emit8(0x8D);
        self.emit8(0x04);
        self.emit8(0x37); // lea rax, [rdi + rsi]
        self.mov64imm(11, @as(u64, 2) << 62);
        self.emit8(0x4C);
        self.emit8(0x09);
        self.emit8(0xD8); // or rax, r11
        self.emit8(0x49);
        self.emit8(0x89);
        self.emit8(0x40);
        self.emit8(0x08); // mov [r8 + 8], rax
        const ur_found = self.emitJmpReloc(.code_offset, 0, 0);
        self.relocs[ur_dir_next].target_id = self.code_len;
        self.relocs[ur_dir_next2].target_id = self.code_len;
        // (the not-found path continues here; `ur_found` jumps past it)
        self.emitAluRegImm32(0, 8, 16);
        self.emit8(0x48);
        self.emit8(0xFF);
        self.emit8(0xC9); // dec rcx
        _ = self.emitJccReloc(0x5, .code_offset, ur_dir_loop, 0); // jnz

        // Not found: unlock and report 0.
        self.relocs[ur_dir_done].target_id = self.code_len;
        self.emit8(0x49);
        self.emit8(0xC7);
        self.emit8(0x82);
        self.emit32(0xA8);
        self.emit32(0); // release region_lock
        self.xorReg(0, 0);
        self.emit8(0xC3);

        self.relocs[ur_found].target_id = self.code_len;
        self.emit8(0x49);
        self.emit8(0xC7);
        self.emit8(0x82);
        self.emit32(0xA8);
        self.emit32(0); // release region_lock
        // Invalidate all four inline chunk-cache entries: low bound = -1.
        self.mov64imm(10, DATA_VADDR);
        inline for ([_]u32{ 0xC0, 0xD0, 0xE0, 0xF0 }) |off| {
            // `49 C7 82 <disp32> <imm32>` = `mov qword [r10+disp32], imm32`.
            //
            // The ModRM must be 0x82, not 0x81: rm=010 is r10 (with REX.B),
            // while rm=001 is r9. This was 0x81 and wrote the four cache slots
            // to `[r9+disp]` - a garbage pointer, so unregistering a region
            // segfaulted instead of returning. Same four slots the program
            // entry initialises to -1.
            self.emit8(0x49);
            self.emit8(0xC7);
            self.emit8(0x82);
            self.emit32(off);
            self.emit32(0xFFFFFFFF);
        }
        self.mov64imm(0, 1);
        self.emit8(0xC3);

        const ur_fail_pos = self.code_len;
        self.relocs[ur_null].target_id = ur_fail_pos;
        self.xorReg(10, 10);
        self.xorReg(0, 0);
        self.emit8(0xC3);
    }

    fn emitArrayRoutines(self: *IRCodegen) void {
        // Handle layout (24 bytes): [0]=len, [8]=cap, [16]=data_ptr

        // ── __lir_array_new(rdi = cap) -> rax = handle ──────────
        self.array_new_offset = self.code_len;
        self.pushReg(3); // rbx
        self.pushReg(12);
        self.subRspImm(8); // 16-byte stack aligned
        self.emitCmpRegImm32(7, 8);
        self.emit8(0x73);
        self.emit8(0x05);
        self.mov64imm(7, 8);
        self.mov64imm(11, @as(u64, 1) << 28);
        self.emit8(0x4C);
        self.emit8(0x39);
        self.emit8(0xDF); // cmp rdi, r11
        const an_cap_ok = self.emitJccReloc(0x6, .code_offset, 0, 0); // jbe
        self.emit8(0x0F);
        self.emit8(0x0B); // ud2
        self.relocs[an_cap_ok].target_id = self.code_len;
        self.movRegReg(3, 7); // rbx = cap
        self.emit8(0x48);
        self.emit8(0xC1);
        self.emit8(0xE7);
        self.emit8(0x03); // shl rdi, 3
        self.emitCallReloc(.malloc_fn, 0);
        self.emitTestRegZeroTrap(0);
        self.movRegReg(12, 0); // r12 = data_ptr
        self.movRegReg(7, 12);
        self.movRegReg(1, 3);
        self.emitByteZeroQwords();
        self.mov64imm(7, 24);
        self.emitCallReloc(.malloc_fn, 0);
        self.emitTestRegZeroTrap(0);
        self.emit8(0x48);
        self.emit8(0xC7);
        self.emit8(0x00);
        self.emit32(0); // [rax+0] = 0
        self.emit8(0x48);
        self.emit8(0x89);
        self.emit8(0x58);
        self.emit8(0x08); // [rax+8] = rbx
        self.emit8(0x4C);
        self.emit8(0x89);
        self.emit8(0x60);
        self.emit8(0x10); // [rax+16] = r12
        self.addRspImm(8);
        self.popReg(12);
        self.popReg(3);
        self.emit8(0xC3);

        // ── __lir_array_push(rdi = arr, rsi = val) -> rax = arr ─
        self.array_push_offset = self.code_len;
        self.emitPtrTrap(7);
        self.emit8(0x48);
        self.emit8(0x8B);
        self.emit8(0x0F); // rcx = [rdi+0] (len)
        self.emit8(0x48);
        self.emit8(0x3B);
        self.emit8(0x4F);
        self.emit8(0x08); // cmp rcx, [rdi+8] (cap)
        const ap_fast = self.emitJccReloc(0x2, .code_offset, 0, 0); // jb fast
        self.pushReg(3);
        self.pushReg(12);
        self.pushReg(13);
        self.pushReg(14);
        self.pushReg(15);
        self.movRegReg(3, 7); // rbx = arr
        self.movRegReg(12, 6); // r12 = val
        self.movRegReg(13, 1); // r13 = old_len
        self.emit8(0x4C);
        self.emit8(0x8B);
        self.emit8(0x73);
        self.emit8(0x08); // r14 = cap
        self.emitCmpRegImm32(14, 8);
        const ap_min_ok = self.emitJccReloc(0x3, .code_offset, 0, 0); // jae
        self.mov64imm(14, 8);
        self.relocs[ap_min_ok].target_id = self.code_len;
        self.emit8(0x49);
        self.emit8(0xD1);
        self.emit8(0xE6); // shl r14, 1 (new_cap)
        self.mov64imm(11, @as(u64, 1) << 28);
        self.emit8(0x4D);
        self.emit8(0x39);
        self.emit8(0xDE); // cmp r14, r11
        const ap_cap_ok = self.emitJccReloc(0x6, .code_offset, 0, 0); // jbe
        self.emit8(0x0F);
        self.emit8(0x0B); // ud2
        self.relocs[ap_cap_ok].target_id = self.code_len;
        self.movRegReg(7, 14);
        self.emit8(0x48);
        self.emit8(0xC1);
        self.emit8(0xE7);
        self.emit8(0x03); // rdi = new_cap * 8
        self.emitCallReloc(.malloc_fn, 0);
        self.emitTestRegZeroTrap(0);
        self.movRegReg(15, 0); // r15 = new_data
        self.movRegReg(7, 15);
        self.emit8(0x48);
        self.emit8(0x8B);
        self.emit8(0x73);
        self.emit8(0x10); // rsi = [rbx+16] (old_data)
        self.movRegReg(1, 13);
        self.emit8(0x48);
        self.emit8(0xC1);
        self.emit8(0xE1);
        self.emit8(0x03); // rcx = old_len * 8
        self.emitByteCopy();
        self.emit8(0x48);
        self.emit8(0x8B);
        self.emit8(0x7B);
        self.emit8(0x10); // rdi = old_data
        self.emitCallReloc(.free_fn, 0);
        self.emit8(0x4C);
        self.emit8(0x89);
        self.emit8(0x73);
        self.emit8(0x08); // [rbx+8] = new_cap
        self.emit8(0x4C);
        self.emit8(0x89);
        self.emit8(0x7B);
        self.emit8(0x10); // [rbx+16] = new_data
        self.movRegReg(7, 3);
        self.movRegReg(6, 12);
        self.movRegReg(1, 13);
        self.popReg(15);
        self.popReg(14);
        self.popReg(13);
        self.popReg(12);
        self.popReg(3);

        self.relocs[ap_fast].target_id = self.code_len;
        self.emit8(0x48);
        self.emit8(0x8B);
        self.emit8(0x57);
        self.emit8(0x10); // rdx = [rdi+16]
        self.emit8(0x48);
        self.emit8(0x89);
        self.emit8(0x34);
        self.emit8(0xCA); // [rdx + rcx*8] = rsi
        self.emit8(0x48);
        self.emit8(0xFF);
        self.emit8(0x07); // inc qword [rdi]
        self.movRegReg(0, 7);
        self.emit8(0xC3);

        // ── __lir_array_get(rdi = arr, rsi = idx) -> rax = val ──
        self.array_get_offset = self.code_len;
        self.emitPtrTrap(7);
        self.emit8(0x48);
        self.emit8(0x3B);
        self.emit8(0x37); // cmp rsi, [rdi] (unsigned idx < len)
        const ag_ok = self.emitJccReloc(0x2, .code_offset, 0, 0); // jb
        self.emit8(0x0F);
        self.emit8(0x0B); // ud2
        self.relocs[ag_ok].target_id = self.code_len;
        self.emit8(0x48);
        self.emit8(0x8B);
        self.emit8(0x57);
        self.emit8(0x10); // rdx = [rdi+16]
        self.emit8(0x48);
        self.emit8(0x8B);
        self.emit8(0x04);
        self.emit8(0xF2); // rax = [rdx + rsi*8]
        self.emit8(0xC3);

        // ── __lir_array_set(rdi = arr, rsi = idx, rdx = val) -> rax = arr ─
        self.array_set_offset = self.code_len;
        self.emitPtrTrap(7);
        self.emit8(0x48);
        self.emit8(0x85);
        self.emit8(0xF6); // test rsi, rsi
        self.emit8(0x79);
        self.emit8(0x02); // jns +2
        self.emit8(0x0F);
        self.emit8(0x0B); // ud2
        self.emit8(0x48);
        self.emit8(0x3B);
        self.emit8(0x77);
        self.emit8(0x08); // cmp rsi, [rdi+8]
        const as_fast = self.emitJccReloc(0x2, .code_offset, 0, 0); // jb
        self.mov64imm(11, @as(u64, 1) << 28);
        self.emit8(0x4C);
        self.emit8(0x39);
        self.emit8(0xDE); // cmp rsi, r11
        const as_idx_ok = self.emitJccReloc(0x2, .code_offset, 0, 0); // jb
        self.emit8(0x0F);
        self.emit8(0x0B); // ud2
        self.relocs[as_idx_ok].target_id = self.code_len;
        self.pushReg(3);
        self.pushReg(12);
        self.pushReg(13);
        self.pushReg(14);
        self.pushReg(15);
        self.movRegReg(3, 7); // rbx = arr
        self.movRegReg(12, 6); // r12 = idx
        self.movRegReg(13, 2); // r13 = val
        self.emit8(0x4C);
        self.emit8(0x8B);
        self.emit8(0x73);
        self.emit8(0x08); // r14 = cap
        self.emitCmpRegImm32(14, 8);
        const as_min_ok = self.emitJccReloc(0x3, .code_offset, 0, 0);
        self.mov64imm(14, 8);
        self.relocs[as_min_ok].target_id = self.code_len;
        self.emit8(0x49);
        self.emit8(0xD1);
        self.emit8(0xE6); // shl r14, 1
        self.emitLeaRegDisp(0, 12, 1); // rax = idx + 1
        self.emit8(0x49);
        self.emit8(0x39);
        self.emit8(0xC6); // cmp r14, rax
        self.emit8(0x73);
        self.emit8(0x03); // jae +3
        self.movRegReg(14, 0); // r14 = idx + 1
        self.movRegReg(7, 14);
        self.emit8(0x48);
        self.emit8(0xC1);
        self.emit8(0xE7);
        self.emit8(0x03);
        self.emitCallReloc(.malloc_fn, 0);
        self.emitTestRegZeroTrap(0);
        self.movRegReg(15, 0);
        self.movRegReg(7, 15);
        self.movRegReg(1, 14);
        self.emitByteZeroQwords();
        self.movRegReg(7, 15);
        self.emit8(0x48);
        self.emit8(0x8B);
        self.emit8(0x73);
        self.emit8(0x10); // rsi = old_data
        self.emit8(0x48);
        self.emit8(0x8B);
        self.emit8(0x0B); // rcx = old_len
        self.emit8(0x48);
        self.emit8(0xC1);
        self.emit8(0xE1);
        self.emit8(0x03);
        self.emitByteCopy();
        self.emit8(0x48);
        self.emit8(0x8B);
        self.emit8(0x7B);
        self.emit8(0x10);
        self.emitCallReloc(.free_fn, 0);
        self.emit8(0x4C);
        self.emit8(0x89);
        self.emit8(0x73);
        self.emit8(0x08);
        self.emit8(0x4C);
        self.emit8(0x89);
        self.emit8(0x7B);
        self.emit8(0x10);
        self.movRegReg(7, 3);
        self.movRegReg(6, 12);
        self.movRegReg(2, 13);
        self.popReg(15);
        self.popReg(14);
        self.popReg(13);
        self.popReg(12);
        self.popReg(3);

        self.relocs[as_fast].target_id = self.code_len;
        self.emit8(0x48);
        self.emit8(0x8B);
        self.emit8(0x4F);
        self.emit8(0x10); // rcx = [rdi+16]
        self.emit8(0x48);
        self.emit8(0x89);
        self.emit8(0x14);
        self.emit8(0xF1); // [rcx + rsi*8] = rdx
        self.emit8(0x48);
        self.emit8(0x8D);
        self.emit8(0x46);
        self.emit8(0x01); // rax = idx + 1
        self.emit8(0x48);
        self.emit8(0x3B);
        self.emit8(0x07); // cmp rax, [rdi]
        self.emit8(0x76);
        self.emit8(0x03); // jbe +3
        self.emit8(0x48);
        self.emit8(0x89);
        self.emit8(0x07); // [rdi] = rax
        self.movRegReg(0, 7);
        self.emit8(0xC3);
    }

    fn emitSplitRoutine(self: *IRCodegen) void {
        // __lir_split(rdi = str, rsi = delim) -> rax = array of substrings
        self.split_offset = self.code_len;
        self.emitPtrTrap(7);
        self.emitPtrTrap(6);
        self.pushReg(3); // rbx
        self.pushReg(12);
        self.pushReg(13);
        self.pushReg(14);
        self.pushReg(15);
        self.subRspImm(16); // [rsp+0]=start, [rsp+8]=cur

        self.movRegReg(3, 7); // rbx = str
        self.emit8(0x4C);
        self.emit8(0x8B);
        self.emit8(0x67);
        self.emit8(0xF8); // r12 = [rdi - 8] (hay_len)
        self.movRegReg(13, 6); // r13 = delim
        self.emit8(0x4C);
        self.emit8(0x8B);
        self.emit8(0x76);
        self.emit8(0xF8); // r14 = [rsi - 8] (delim_len)

        // Allocate growable dynamic array (cap = 16)
        self.mov64imm(7, 16);
        self.emitCallReloc(.array_new_fn, 0);
        self.movRegReg(15, 0); // r15 = arr

        // start = 0, cur = 0
        self.emit8(0x48);
        self.emit8(0xC7);
        self.emit8(0x04);
        self.emit8(0x24);
        self.emit32(0);
        self.emit8(0x48);
        self.emit8(0xC7);
        self.emit8(0x44);
        self.emit8(0x24);
        self.emit8(0x08);
        self.emit32(0);

        // If delim_len == 0, jump to emit_tail (returns whole string)
        self.emit8(0x4D);
        self.emit8(0x85);
        self.emit8(0xF6);
        const j_empty_delim = self.emitJccReloc(0x4, .code_offset, 0, 0);

        // Scan loop: while (cur + delim_len <= hay_len)
        const scan_top = self.code_len;
        self.emit8(0x48);
        self.emit8(0x8B);
        self.emit8(0x44);
        self.emit8(0x24);
        self.emit8(0x08); // rax = cur
        self.emit8(0x4A);
        self.emit8(0x8D);
        self.emit8(0x0C);
        self.emit8(0x30); // rcx = cur + delim_len
        self.emit8(0x4C);
        self.emit8(0x39);
        self.emit8(0xE1);
        const j_tail = self.emitJccReloc(0x7, .code_offset, 0, 0);

        // Compare r14 bytes between [rbx + rax] and [r13]
        self.emit8(0x48);
        self.emit8(0x8D);
        self.emit8(0x34);
        self.emit8(0x03); // lea rsi, [rbx + rax]
        self.movRegReg(7, 13); // rdi = delim
        self.movRegReg(1, 14); // rcx = delim_len
        self.emit8(0xFC);
        self.emit8(0xF3);
        self.emit8(0xA6); // repe cmpsb
        const j_no_match = self.emitJccReloc(0x5, .code_offset, 0, 0);

        // Match! Create slice [start .. cur)
        self.emit8(0x48);
        self.emit8(0x8B);
        self.emit8(0x44);
        self.emit8(0x24);
        self.emit8(0x08); // rax = cur
        self.emit8(0x48);
        self.emit8(0x2B);
        self.emit8(0x04);
        self.emit8(0x24); // rax = cur - start = seg_len
        self.pushReg(0);
        self.emitLeaRegDisp(7, 0, 9);
        self.emitCallReloc(.malloc_fn, 0);
        self.emitTestRegZeroTrap(0);
        self.popReg(1); // rcx = seg_len
        self.emit8(0x48);
        self.emit8(0x89);
        self.emit8(0x08); // [buf] = seg_len
        self.emitLeaRegDisp(7, 0, 8);
        self.pushReg(7);
        self.emit8(0x48);
        self.emit8(0x8B);
        self.emit8(0x74);
        self.emit8(0x24);
        self.emit8(0x08); // rsi = start (rsp+8)
        self.emit8(0x48);
        self.emit8(0x01);
        self.emit8(0xDE);
        self.emitByteCopy();
        self.emit8(0xC6);
        self.emit8(0x07);
        self.emit8(0x00);
        self.popReg(6); // rsi = str_ptr
        self.movRegReg(7, 15); // rdi = arr
        self.emitCallReloc(.array_push_fn, 0);

        // cur += delim_len; start = cur
        self.emit8(0x48);
        self.emit8(0x8B);
        self.emit8(0x44);
        self.emit8(0x24);
        self.emit8(0x08);
        self.emit8(0x4C);
        self.emit8(0x01);
        self.emit8(0xF0);
        self.emit8(0x48);
        self.emit8(0x89);
        self.emit8(0x44);
        self.emit8(0x24);
        self.emit8(0x08);
        self.emit8(0x48);
        self.emit8(0x89);
        self.emit8(0x04);
        self.emit8(0x24);
        _ = self.emitJmpReloc(.code_offset, scan_top, 0);

        self.relocs[j_no_match].target_id = self.code_len;
        self.emit8(0x48);
        self.emit8(0xFF);
        self.emit8(0x44);
        self.emit8(0x24);
        self.emit8(0x08);
        _ = self.emitJmpReloc(.code_offset, scan_top, 0);

        // Emit trailing tail segment [start .. hay_len)
        const tail_pos = self.code_len;
        self.relocs[j_empty_delim].target_id = tail_pos;
        self.relocs[j_tail].target_id = tail_pos;

        self.movRegReg(0, 12);
        self.emit8(0x48);
        self.emit8(0x2B);
        self.emit8(0x04);
        self.emit8(0x24);
        self.pushReg(0);
        self.emitLeaRegDisp(7, 0, 9);
        self.emitCallReloc(.malloc_fn, 0);
        self.emitTestRegZeroTrap(0);
        self.popReg(1);
        self.emit8(0x48);
        self.emit8(0x89);
        self.emit8(0x08);
        self.emitLeaRegDisp(7, 0, 8);
        self.pushReg(7);
        self.emit8(0x48);
        self.emit8(0x8B);
        self.emit8(0x74);
        self.emit8(0x24);
        self.emit8(0x08);
        self.emit8(0x48);
        self.emit8(0x01);
        self.emit8(0xDE);
        self.emitByteCopy();
        self.emit8(0xC6);
        self.emit8(0x07);
        self.emit8(0x00);
        self.popReg(6);
        self.movRegReg(7, 15);
        self.emitCallReloc(.array_push_fn, 0);

        self.movRegReg(0, 15);
        self.addRspImm(16);
        self.popReg(15);
        self.popReg(14);
        self.popReg(13);
        self.popReg(12);
        self.popReg(3);
        self.emit8(0xC3);
    }

    fn emitFloatRoutines(self: *IRCodegen) void {
        // Helper to emit a 64-bit f64 constant into an xmm register via rax
        const emitXmmConst = struct {
            fn f(cg: *IRCodegen, xmm_reg: u8, val: f64) void {
                cg.mov64imm(0, @bitCast(val));
                cg.emit8(0x66);
                cg.emit8(0x48);
                cg.emit8(0x0F);
                cg.emit8(0x6E);
                cg.emit8(0xC0 | ((xmm_reg & 7) << 3)); // movq xmm, rax
            }
        }.f;

        // ── __lir_float_to_str(rdi = f64_bits) -> rax = LIR heap string ─
        self.float_to_str_offset = self.code_len;
        self.pushReg(3); // rbx
        self.pushReg(12);
        self.pushReg(13);
        self.pushReg(14);
        self.pushReg(15); // 5 pushes -> 16B aligned
        self.subRspImm(48); // [rsp..+32] scratch digits, [rsp+32]=exp
        self.movRegReg(14, 7); // r14 = raw f64 bits

        self.mov64imm(7, 64);
        self.emitCallReloc(.malloc_fn, 0);
        self.emitTestRegZeroTrap(0);
        self.movRegReg(12, 0); // r12 = base alloc
        self.emitLeaRegDisp(13, 12, 8); // r13 = write cursor

        // Extract sign bit in r15 (0 or 1), |x| bits in r14
        self.movRegReg(15, 14);
        self.emit8(0x49);
        self.emit8(0xC1);
        self.emit8(0xEF);
        self.emit8(63); // shr r15, 63
        self.mov64imm(0, 0x7FFF_FFFF_FFFF_FFFF);
        self.emit8(0x49);
        self.emit8(0x21);
        self.emit8(0xC6); // and r14, rax

        // Check NaN / Inf: exp == 0x7FF
        self.movRegReg(0, 14);
        self.emit8(0x48);
        self.emit8(0xC1);
        self.emit8(0xE8);
        self.emit8(52);
        self.emitCmpRegImm32(0, 0x7FF);
        const fts_finite = self.emitJccReloc(0x5, .code_offset, 0, 0); // jne
        // Non-finite: check mantissa
        self.movRegReg(0, 14);
        self.emit8(0x48);
        self.emit8(0xC1);
        self.emit8(0xE0);
        self.emit8(12);
        const fts_inf = self.emitJccReloc(0x4, .code_offset, 0, 0); // jz
        // NaN
        self.emit8(0x41);
        self.emit8(0xC6);
        self.emit8(0x45);
        self.emit8(0);
        self.emit8('n');
        self.emit8(0x41);
        self.emit8(0xC6);
        self.emit8(0x45);
        self.emit8(1);
        self.emit8('a');
        self.emit8(0x41);
        self.emit8(0xC6);
        self.emit8(0x45);
        self.emit8(2);
        self.emit8('n');
        self.emit8(0x49);
        self.emit8(0x83);
        self.emit8(0xC5);
        self.emit8(3);
        const fts_nan_done = self.emitJmpReloc(.code_offset, 0, 0);

        // Inf / -Inf
        self.relocs[fts_inf].target_id = self.code_len;
        self.emit8(0x4D);
        self.emit8(0x85);
        self.emit8(0xFF);
        const fts_pos_inf = self.emitJccReloc(0x4, .code_offset, 0, 0);
        self.emit8(0x41);
        self.emit8(0xC6);
        self.emit8(0x45);
        self.emit8(0);
        self.emit8('-');
        self.emit8(0x49);
        self.emit8(0xFF);
        self.emit8(0xC5);
        self.relocs[fts_pos_inf].target_id = self.code_len;
        self.emit8(0x41);
        self.emit8(0xC6);
        self.emit8(0x45);
        self.emit8(0);
        self.emit8('i');
        self.emit8(0x41);
        self.emit8(0xC6);
        self.emit8(0x45);
        self.emit8(1);
        self.emit8('n');
        self.emit8(0x41);
        self.emit8(0xC6);
        self.emit8(0x45);
        self.emit8(2);
        self.emit8('f');
        self.emit8(0x49);
        self.emit8(0x83);
        self.emit8(0xC5);
        self.emit8(3);
        const fts_inf_done = self.emitJmpReloc(.code_offset, 0, 0);

        // Finite
        self.relocs[fts_finite].target_id = self.code_len;
        self.emit8(0x4D);
        self.emit8(0x85);
        self.emit8(0xFF);
        const fts_no_minus = self.emitJccReloc(0x4, .code_offset, 0, 0);
        self.emit8(0x41);
        self.emit8(0xC6);
        self.emit8(0x45);
        self.emit8(0);
        self.emit8('-');
        self.emit8(0x49);
        self.emit8(0xFF);
        self.emit8(0xC5);
        self.relocs[fts_no_minus].target_id = self.code_len;

        // Check == 0.0
        self.emit8(0x4D);
        self.emit8(0x85);
        self.emit8(0xF6);
        const fts_nz = self.emitJccReloc(0x5, .code_offset, 0, 0);
        self.emit8(0x41);
        self.emit8(0xC6);
        self.emit8(0x45);
        self.emit8(0);
        self.emit8('0');
        self.emit8(0x41);
        self.emit8(0xC6);
        self.emit8(0x45);
        self.emit8(1);
        self.emit8('.');
        self.emit8(0x41);
        self.emit8(0xC6);
        self.emit8(0x45);
        self.emit8(2);
        self.emit8('0');
        self.emit8(0x49);
        self.emit8(0x83);
        self.emit8(0xC5);
        self.emit8(3);
        const fts_zero_done = self.emitJmpReloc(.code_offset, 0, 0);

        self.relocs[fts_nz].target_id = self.code_len;
        // Load |x| into xmm0; check scientific normalization threshold (>= 1e15 or < 1e-4)
        self.emit8(0x66);
        self.emit8(0x49);
        self.emit8(0x0F);
        self.emit8(0x6E);
        self.emit8(0xC6); // movq xmm0, r14
        self.emit8(0x48);
        self.emit8(0xC7);
        self.emit8(0x44);
        self.emit8(0x24);
        self.emit8(32);
        self.emit32(0); // exp = 0
        self.xorReg(3, 3); // rbx = use_sci = 0

        emitXmmConst(self, 1, 1.0e15);
        self.emit8(0x66);
        self.emit8(0x0F);
        self.emit8(0x2E);
        self.emit8(0xC1); // ucomisd xmm0, xmm1
        const fts_check_small = self.emitJccReloc(0x2, .code_offset, 0, 0); // jb
        self.mov64imm(3, 1); // use_sci = 1
        const fts_norm_hi = self.code_len;
        emitXmmConst(self, 1, 10.0);
        self.emit8(0x66);
        self.emit8(0x0F);
        self.emit8(0x2E);
        self.emit8(0xC1);
        const fts_hi_done = self.emitJccReloc(0x2, .code_offset, 0, 0); // jb
        emitXmmConst(self, 1, 0.1);
        self.emit8(0xF2);
        self.emit8(0x0F);
        self.emit8(0x59);
        self.emit8(0xC1); // mulsd xmm0, 0.1
        self.emit8(0x48);
        self.emit8(0xFF);
        self.emit8(0x44);
        self.emit8(0x24);
        self.emit8(32); // inc exp
        _ = self.emitJmpReloc(.code_offset, fts_norm_hi, 0);

        self.relocs[fts_check_small].target_id = self.code_len;
        emitXmmConst(self, 1, 1.0e-4);
        self.emit8(0x66);
        self.emit8(0x0F);
        self.emit8(0x2E);
        self.emit8(0xC1);
        const fts_norm_done = self.emitJccReloc(0x3, .code_offset, 0, 0); // jae
        self.mov64imm(3, 1);
        self.mov64imm(1, 350); // iteration cap
        const fts_norm_lo = self.code_len;
        emitXmmConst(self, 1, 1.0);
        self.emit8(0x66);
        self.emit8(0x0F);
        self.emit8(0x2E);
        self.emit8(0xC1);
        const fts_lo_done = self.emitJccReloc(0x3, .code_offset, 0, 0); // jae
        emitXmmConst(self, 1, 10.0);
        self.emit8(0xF2);
        self.emit8(0x0F);
        self.emit8(0x59);
        self.emit8(0xC1); // mulsd xmm0, 10.0
        self.emit8(0x48);
        self.emit8(0xFF);
        self.emit8(0x4C);
        self.emit8(0x24);
        self.emit8(32); // dec exp
        self.emit8(0x48);
        self.emit8(0xFF);
        self.emit8(0xC9);
        _ = self.emitJccReloc(0x5, .code_offset, fts_norm_lo, 0); // jnz

        const norm_join = self.code_len;
        self.relocs[fts_hi_done].target_id = norm_join;
        self.relocs[fts_norm_done].target_id = norm_join;
        self.relocs[fts_lo_done].target_id = norm_join;

        // Split xmm0 into r14 = int_part, rax = round((x - int_part) * 1_000_000)
        self.emit8(0xF2);
        self.emit8(0x4C);
        self.emit8(0x0F);
        self.emit8(0x2C);
        self.emit8(0xF0); // cvttsd2si r14, xmm0
        self.emit8(0xF2);
        self.emit8(0x49);
        self.emit8(0x0F);
        self.emit8(0x2A);
        self.emit8(0xCE); // cvtsi2sd xmm1, r14
        self.emit8(0xF2);
        self.emit8(0x0F);
        self.emit8(0x5C);
        self.emit8(0xC1); // subsd xmm0, xmm1
        emitXmmConst(self, 1, 1_000_000.0);
        self.emit8(0xF2);
        self.emit8(0x0F);
        self.emit8(0x59);
        self.emit8(0xC1);
        emitXmmConst(self, 1, 0.5);
        self.emit8(0xF2);
        self.emit8(0x0F);
        self.emit8(0x58);
        self.emit8(0xC1);
        self.emit8(0xF2);
        self.emit8(0x48);
        self.emit8(0x0F);
        self.emit8(0x2C);
        self.emit8(0xC0); // cvttsd2si rax, xmm0
        self.emitCmpRegImm32(0, 1_000_000);
        const fts_no_carry = self.emitJccReloc(0xC, .code_offset, 0, 0); // jl
        self.emit8(0x48);
        self.emit8(0x2D);
        self.emit32(1_000_000); // sub eax, 1_000_000
        self.emit8(0x49);
        self.emit8(0xFF);
        self.emit8(0xC6); // inc r14
        self.relocs[fts_no_carry].target_id = self.code_len;
        self.emit8(0x48);
        self.emit8(0x89);
        self.emit8(0x44);
        self.emit8(0x24);
        self.emit8(40); // save frac at [rsp+40]

        // Format int_part (r14) backwards into [rsp+24..0]
        self.movRegReg(0, 14);
        self.emit8(0x48);
        self.emit8(0x8D);
        self.emit8(0x74);
        self.emit8(0x24);
        self.emit8(24); // rsi = end
        self.movRegReg(7, 6);
        const fts_idiv = self.code_len;
        self.mov64imm(9, 10);
        self.xorReg(2, 2);
        self.emit8(0x49);
        self.emit8(0xF7);
        self.emit8(0xF1); // div r9
        self.emit8(0x80);
        self.emit8(0xC2);
        self.emit8('0');
        self.emit8(0x48);
        self.emit8(0xFF);
        self.emit8(0xCE);
        self.emit8(0x88);
        self.emit8(0x16);
        self.emit8(0x48);
        self.emit8(0x85);
        self.emit8(0xC0);
        _ = self.emitJccReloc(0x5, .code_offset, fts_idiv, 0);
        // Copy integer digits to r13
        self.movRegReg(1, 7);
        self.emit8(0x48);
        self.emit8(0x29);
        self.emit8(0xF1); // rcx = len
        self.movRegReg(7, 13);
        self.emit8(0x49);
        self.emit8(0x01);
        self.emit8(0xCD); // r13 += len
        self.emitByteCopy();

        // Emit '.'
        self.emit8(0x41);
        self.emit8(0xC6);
        self.emit8(0x45);
        self.emit8(0);
        self.emit8('.');
        self.emit8(0x49);
        self.emit8(0xFF);
        self.emit8(0xC5);

        // Format 6 fractional digits at [rsp..rsp+6]
        self.emit8(0x48);
        self.emit8(0x8B);
        self.emit8(0x44);
        self.emit8(0x24);
        self.emit8(40); // rax = frac
        self.mov64imm(1, 6);
        const fts_floop = self.code_len;
        self.mov64imm(9, 10);
        self.xorReg(2, 2);
        self.emit8(0x49);
        self.emit8(0xF7);
        self.emit8(0xF1);
        self.emit8(0x80);
        self.emit8(0xC2);
        self.emit8('0');
        self.emit8(0x88);
        self.emit8(0x54);
        self.emit8(0x0C);
        self.emit8(0xFF); // mov [rsp + rcx - 1], dl
        self.emit8(0x48);
        self.emit8(0xFF);
        self.emit8(0xC9);
        _ = self.emitJccReloc(0x5, .code_offset, fts_floop, 0);

        // Trim trailing '0's keeping at least 1 digit
        self.mov64imm(1, 6);
        const fts_trim = self.code_len;
        self.emitCmpRegImm32(1, 1);
        const fts_trim_done = self.emitJccReloc(0x6, .code_offset, 0, 0); // jbe
        self.emit8(0x80);
        self.emit8(0x7C);
        self.emit8(0x0C);
        self.emit8(0xFF);
        self.emit8('0'); // cmp byte [rsp + rcx - 1], '0'
        const fts_trim_stop = self.emitJccReloc(0x5, .code_offset, 0, 0); // jne
        self.emit8(0x48);
        self.emit8(0xFF);
        self.emit8(0xC9);
        _ = self.emitJmpReloc(.code_offset, fts_trim, 0);
        self.relocs[fts_trim_done].target_id = self.code_len;
        self.relocs[fts_trim_stop].target_id = self.code_len;

        self.movRegReg(6, 4); // rsi = rsp
        self.movRegReg(7, 13);
        self.emit8(0x49);
        self.emit8(0x01);
        self.emit8(0xCD);
        self.emitByteCopy();

        // Append exponent if use_sci (rbx != 0)
        self.emit8(0x48);
        self.emit8(0x85);
        self.emit8(0xDB);
        const fts_no_sci = self.emitJccReloc(0x4, .code_offset, 0, 0);
        self.emit8(0x41);
        self.emit8(0xC6);
        self.emit8(0x45);
        self.emit8(0);
        self.emit8('e');
        self.emit8(0x49);
        self.emit8(0xFF);
        self.emit8(0xC5);
        self.emit8(0x48);
        self.emit8(0x8B);
        self.emit8(0x44);
        self.emit8(0x24);
        self.emit8(32); // rax = exp
        self.emit8(0x48);
        self.emit8(0x85);
        self.emit8(0xC0);
        const fts_exp_pos = self.emitJccReloc(0x9, .code_offset, 0, 0); // jns
        self.emit8(0x48);
        self.emit8(0xF7);
        self.emit8(0xD8); // neg rax
        self.emit8(0x41);
        self.emit8(0xC6);
        self.emit8(0x45);
        self.emit8(0);
        self.emit8('-');
        const fts_exp_sign = self.emitJmpReloc(.code_offset, 0, 0);
        self.relocs[fts_exp_pos].target_id = self.code_len;
        self.emit8(0x41);
        self.emit8(0xC6);
        self.emit8(0x45);
        self.emit8(0);
        self.emit8('+');
        self.relocs[fts_exp_sign].target_id = self.code_len;
        self.emit8(0x49);
        self.emit8(0xFF);
        self.emit8(0xC5);
        self.emit8(0x48);
        self.emit8(0x8D);
        self.emit8(0x74);
        self.emit8(0x24);
        self.emit8(24);
        self.movRegReg(7, 6);
        const fts_ediv = self.code_len;
        self.mov64imm(9, 10);
        self.xorReg(2, 2);
        self.emit8(0x49);
        self.emit8(0xF7);
        self.emit8(0xF1);
        self.emit8(0x80);
        self.emit8(0xC2);
        self.emit8('0');
        self.emit8(0x48);
        self.emit8(0xFF);
        self.emit8(0xCE);
        self.emit8(0x88);
        self.emit8(0x16);
        self.emit8(0x48);
        self.emit8(0x85);
        self.emit8(0xC0);
        _ = self.emitJccReloc(0x5, .code_offset, fts_ediv, 0);
        self.movRegReg(1, 7);
        self.emit8(0x48);
        self.emit8(0x29);
        self.emit8(0xF1);
        self.movRegReg(7, 13);
        self.emit8(0x49);
        self.emit8(0x01);
        self.emit8(0xCD);
        self.emitByteCopy();

        // Finalize header [r12] = len, [r13] = 0, return r12 + 8
        const fts_finish = self.code_len;
        self.relocs[fts_nan_done].target_id = fts_finish;
        self.relocs[fts_inf_done].target_id = fts_finish;
        self.relocs[fts_zero_done].target_id = fts_finish;
        self.relocs[fts_no_sci].target_id = fts_finish;
        self.emit8(0x41);
        self.emit8(0xC6);
        self.emit8(0x45);
        self.emit8(0);
        self.emit8(0); // null terminate
        self.emitLeaRegDisp(0, 12, 8);
        self.movRegReg(1, 13);
        self.emit8(0x48);
        self.emit8(0x29);
        self.emit8(0xC1); // rcx = r13 - (r12 + 8)
        self.emit8(0x49);
        self.emit8(0x89);
        self.emit8(0x0C);
        self.emit8(0x24); // [r12] = len
        self.addRspImm(48);
        self.popReg(15);
        self.popReg(14);
        self.popReg(13);
        self.popReg(12);
        self.popReg(3);
        self.emit8(0xC3);

        // ── __lir_str_to_float(rdi = str) -> rax = f64 bits ─────
        self.str_to_float_offset = self.code_len;
        self.emitPtrTrap(7);
        self.emit8(0x4C);
        self.emit8(0x8B);
        self.emit8(0x4F);
        self.emit8(0xF8); // r9 = len
        self.xorReg(1, 1); // rcx = cursor
        self.xorReg(8, 8); // r8 = neg
        self.emit8(0x66);
        self.emit8(0x0F);
        self.emit8(0xEF);
        self.emit8(0xC0); // pxor xmm0, xmm0
        emitXmmConst(self, 2, 10.0); // xmm2 = 10.0

        // Skip whitespace
        const stf_ws = self.code_len;
        self.emit8(0x4C);
        self.emit8(0x39);
        self.emit8(0xC9);
        const stf_ret0 = self.emitJccReloc(0x3, .code_offset, 0, 0);
        self.emit8(0x0F);
        self.emit8(0xB6);
        self.emit8(0x04);
        self.emit8(0x0F); // movzx eax, [rdi+rcx]
        self.emitCmpRegImm32(0, ' ');
        const stf_ws_done = self.emitJccReloc(0x7, .code_offset, 0, 0); // ja
        self.emit8(0x48);
        self.emit8(0xFF);
        self.emit8(0xC1);
        _ = self.emitJmpReloc(.code_offset, stf_ws, 0);
        self.relocs[stf_ws_done].target_id = self.code_len;

        // Sign
        self.emitCmpRegImm32(0, '-');
        const stf_not_neg = self.emitJccReloc(0x5, .code_offset, 0, 0);
        self.mov64imm(8, 1);
        self.emit8(0x48);
        self.emit8(0xFF);
        self.emit8(0xC1);
        const stf_sign_done = self.emitJmpReloc(.code_offset, 0, 0);
        self.relocs[stf_not_neg].target_id = self.code_len;
        self.emitCmpRegImm32(0, '+');
        const stf_no_plus = self.emitJccReloc(0x5, .code_offset, 0, 0);
        self.emit8(0x48);
        self.emit8(0xFF);
        self.emit8(0xC1);
        self.relocs[stf_sign_done].target_id = self.code_len;
        self.relocs[stf_no_plus].target_id = self.code_len;

        // Integer part
        const stf_int = self.code_len;
        self.emit8(0x4C);
        self.emit8(0x39);
        self.emit8(0xC9);
        const stf_end1 = self.emitJccReloc(0x3, .code_offset, 0, 0);
        self.emit8(0x0F);
        self.emit8(0xB6);
        self.emit8(0x04);
        self.emit8(0x0F);
        self.emit8(0x83);
        self.emit8(0xE8);
        self.emit8('0'); // sub eax, '0'
        self.emitCmpRegImm32(0, 9);
        const stf_dot_chk = self.emitJccReloc(0x7, .code_offset, 0, 0);
        self.emit8(0xF2);
        self.emit8(0x0F);
        self.emit8(0x59);
        self.emit8(0xC2); // mulsd xmm0, xmm2
        self.emit8(0xF2);
        self.emit8(0x48);
        self.emit8(0x0F);
        self.emit8(0x2A);
        self.emit8(0xC8); // cvtsi2sd xmm1, rax
        self.emit8(0xF2);
        self.emit8(0x0F);
        self.emit8(0x58);
        self.emit8(0xC1); // addsd xmm0, xmm1
        self.emit8(0x48);
        self.emit8(0xFF);
        self.emit8(0xC1);
        _ = self.emitJmpReloc(.code_offset, stf_int, 0);

        // Dot check
        self.relocs[stf_dot_chk].target_id = self.code_len;
        self.emit8(0x0F);
        self.emit8(0xB6);
        self.emit8(0x04);
        self.emit8(0x0F);
        self.emitCmpRegImm32(0, '.');
        const stf_exp_chk = self.emitJccReloc(0x5, .code_offset, 0, 0);
        self.emit8(0x48);
        self.emit8(0xFF);
        self.emit8(0xC1);
        // Frac integer + pow10 in xmm3 (avoid 0.1 drift)
        self.xorReg(2, 2); // rdx = frac_int
        self.pushReg(0); // dummy save? keep xmm3 = 1.0 in xmm3
        emitXmmConst(self, 3, 1.0); // Note: trashes rax, ok
        emitXmmConst(self, 2, 10.0); // restore xmm2=10.0
        self.xorReg(10, 10); // digit count <= 17
        const stf_frac = self.code_len;
        self.emit8(0x4C);
        self.emit8(0x39);
        self.emit8(0xC9);
        const stf_frac_done1 = self.emitJccReloc(0x3, .code_offset, 0, 0);
        self.emit8(0x0F);
        self.emit8(0xB6);
        self.emit8(0x04);
        self.emit8(0x0F);
        self.emit8(0x83);
        self.emit8(0xE8);
        self.emit8('0');
        self.emitCmpRegImm32(0, 9);
        const stf_frac_done2 = self.emitJccReloc(0x7, .code_offset, 0, 0);
        self.emit8(0x48);
        self.emit8(0xFF);
        self.emit8(0xC1);
        self.emitCmpRegImm32(10, 17);
        _ = self.emitJccReloc(0x3, .code_offset, stf_frac, 0); // ignore extra >17 digits
        self.emit8(0x49);
        self.emit8(0xFF);
        self.emit8(0xC2);
        self.emit8(0x48);
        self.emit8(0x6B);
        self.emit8(0xD2);
        self.emit8(10); // imul rdx, rdx, 10
        self.emit8(0x48);
        self.emit8(0x01);
        self.emit8(0xC2); // add rdx, rax
        self.emit8(0xF2);
        self.emit8(0x0F);
        self.emit8(0x59);
        self.emit8(0xDA); // mulsd xmm3, xmm2
        _ = self.emitJmpReloc(.code_offset, stf_frac, 0);
        const stf_frac_add = self.code_len;
        self.relocs[stf_frac_done1].target_id = stf_frac_add;
        self.relocs[stf_frac_done2].target_id = stf_frac_add;
        self.popReg(0); // balance stack push above
        self.emit8(0xF2);
        self.emit8(0x48);
        self.emit8(0x0F);
        self.emit8(0x2A);
        self.emit8(0xCA); // cvtsi2sd xmm1, rdx
        self.emit8(0xF2);
        self.emit8(0x0F);
        self.emit8(0x5E);
        self.emit8(0xCB); // divsd xmm1, xmm3
        self.emit8(0xF2);
        self.emit8(0x0F);
        self.emit8(0x58);
        self.emit8(0xC1); // addsd xmm0, xmm1

        // Exponent 'e'/'E'
        self.relocs[stf_exp_chk].target_id = self.code_len;
        self.emit8(0x4C);
        self.emit8(0x39);
        self.emit8(0xC9);
        const stf_end2 = self.emitJccReloc(0x3, .code_offset, 0, 0);
        self.emit8(0x0F);
        self.emit8(0xB6);
        self.emit8(0x04);
        self.emit8(0x0F);
        self.emit8(0x83);
        self.emit8(0xE0);
        self.emit8(0xDF); // and eax, ~0x20 (upper)
        self.emitCmpRegImm32(0, 'E');
        const stf_end3 = self.emitJccReloc(0x5, .code_offset, 0, 0);
        self.emit8(0x48);
        self.emit8(0xFF);
        self.emit8(0xC1);
        self.xorReg(10, 10); // exp_neg
        self.emit8(0x4C);
        self.emit8(0x39);
        self.emit8(0xC9);
        const stf_end4 = self.emitJccReloc(0x3, .code_offset, 0, 0);
        self.emit8(0x0F);
        self.emit8(0xB6);
        self.emit8(0x04);
        self.emit8(0x0F);
        self.emitCmpRegImm32(0, '-');
        const stf_enotneg = self.emitJccReloc(0x5, .code_offset, 0, 0);
        self.mov64imm(10, 1);
        self.emit8(0x48);
        self.emit8(0xFF);
        self.emit8(0xC1);
        const stf_es_done = self.emitJmpReloc(.code_offset, 0, 0);
        self.relocs[stf_enotneg].target_id = self.code_len;
        self.emitCmpRegImm32(0, '+');
        const stf_enoplus = self.emitJccReloc(0x5, .code_offset, 0, 0);
        self.emit8(0x48);
        self.emit8(0xFF);
        self.emit8(0xC1);
        self.relocs[stf_es_done].target_id = self.code_len;
        self.relocs[stf_enoplus].target_id = self.code_len;
        self.xorReg(2, 2); // exp_val
        const stf_eloop = self.code_len;
        self.emit8(0x4C);
        self.emit8(0x39);
        self.emit8(0xC9);
        const stf_edone = self.emitJccReloc(0x3, .code_offset, 0, 0);
        self.emit8(0x0F);
        self.emit8(0xB6);
        self.emit8(0x04);
        self.emit8(0x0F);
        self.emit8(0x83);
        self.emit8(0xE8);
        self.emit8('0');
        self.emitCmpRegImm32(0, 9);
        const stf_edone2 = self.emitJccReloc(0x7, .code_offset, 0, 0);
        self.emit8(0x48);
        self.emit8(0xFF);
        self.emit8(0xC1);
        self.emit8(0x48);
        self.emit8(0x6B);
        self.emit8(0xD2);
        self.emit8(10);
        self.emit8(0x48);
        self.emit8(0x01);
        self.emit8(0xC2);
        self.emitCmpRegImm32(2, 350);
        _ = self.emitJccReloc(0x6, .code_offset, stf_eloop, 0);
        self.mov64imm(2, 350);
        _ = self.emitJmpReloc(.code_offset, stf_eloop, 0);
        const stf_eapply = self.code_len;
        self.relocs[stf_edone].target_id = stf_eapply;
        self.relocs[stf_edone2].target_id = stf_eapply;
        self.emit8(0x48);
        self.emit8(0x85);
        self.emit8(0xD2);
        const stf_ezero = self.emitJccReloc(0x4, .code_offset, 0, 0);
        self.emit8(0x4D);
        self.emit8(0x85);
        self.emit8(0xD2); // test r10, r10
        const stf_ediv_branch = self.emitJccReloc(0x5, .code_offset, 0, 0);
        const stf_emul = self.code_len;
        self.emit8(0xF2);
        self.emit8(0x0F);
        self.emit8(0x59);
        self.emit8(0xC2); // mulsd xmm0, xmm2
        self.emit8(0x48);
        self.emit8(0xFF);
        self.emit8(0xCA); // dec rdx
        _ = self.emitJccReloc(0x5, .code_offset, stf_emul, 0);
        const stf_eend_j = self.emitJmpReloc(.code_offset, 0, 0);
        self.relocs[stf_ediv_branch].target_id = self.code_len;
        const stf_ediv = self.code_len;
        self.emit8(0xF2);
        self.emit8(0x0F);
        self.emit8(0x5E);
        self.emit8(0xC2); // divsd xmm0, xmm2
        self.emit8(0x48);
        self.emit8(0xFF);
        self.emit8(0xCA); // dec rdx
        _ = self.emitJccReloc(0x5, .code_offset, stf_ediv, 0);

        const stf_fin = self.code_len;
        self.relocs[stf_ret0].target_id = stf_fin;
        self.relocs[stf_end1].target_id = stf_fin;
        self.relocs[stf_end2].target_id = stf_fin;
        self.relocs[stf_end3].target_id = stf_fin;
        self.relocs[stf_end4].target_id = stf_fin;
        self.relocs[stf_ezero].target_id = stf_fin;
        self.relocs[stf_eend_j].target_id = stf_fin;
        self.emit8(0x66);
        self.emit8(0x48);
        self.emit8(0x0F);
        self.emit8(0x7E);
        self.emit8(0xC0); // movq rax, xmm0
        self.emit8(0x4D);
        self.emit8(0x85);
        self.emit8(0xC0);
        const stf_pos_ret = self.emitJccReloc(0x4, .code_offset, 0, 0);
        self.mov64imm(1, 0x8000_0000_0000_0000);
        self.emit8(0x48);
        self.emit8(0x31);
        self.emit8(0xC8);
        self.relocs[stf_pos_ret].target_id = self.code_len;
        self.emit8(0xC3);

        // ── __lir_cos(rdi = f64) & __lir_sin(rdi = f64) ──────────
        self.cos_offset = self.code_len;
        self.emit8(0x66);
        self.emit8(0x48);
        self.emit8(0x0F);
        self.emit8(0x6E);
        self.emit8(0xC7); // movq xmm0, rdi
        emitXmmConst(self, 1, std.math.pi * 0.5);
        self.emit8(0xF2);
        self.emit8(0x0F);
        self.emit8(0x58);
        self.emit8(0xC1); // addsd xmm0, pi/2
        const cos_to_sin = self.emitJmpReloc(.code_offset, 0, 0);

        self.sin_offset = self.code_len;
        self.emit8(0x66);
        self.emit8(0x48);
        self.emit8(0x0F);
        self.emit8(0x6E);
        self.emit8(0xC7); // movq xmm0, rdi

        self.relocs[cos_to_sin].target_id = self.code_len;
        // NaN guard: if xmm0 != xmm0 -> return xmm0
        self.emit8(0x66);
        self.emit8(0x0F);
        self.emit8(0x2E);
        self.emit8(0xC0); // ucomisd xmm0, xmm0
        const sin_nan = self.emitJccReloc(0xA, .code_offset, 0, 0); // jp

        // Range reduction: x -= round(x / (2*pi)) * (2*pi)
        emitXmmConst(self, 1, 1.0 / (2.0 * std.math.pi));
        self.emit8(0x66);
        self.emit8(0x0F);
        self.emit8(0x28);
        self.emit8(0xD0); // movapd xmm2, xmm0
        self.emit8(0xF2);
        self.emit8(0x0F);
        self.emit8(0x59);
        self.emit8(0xD1); // mulsd xmm2, xmm1 (x / 2pi)
        self.emit8(0x66);
        self.emit8(0x0F);
        self.emit8(0xEF);
        self.emit8(0xDB); // pxor xmm3, xmm3
        emitXmmConst(self, 1, 0.5);
        self.emit8(0x66);
        self.emit8(0x0F);
        self.emit8(0x2E);
        self.emit8(0xD3); // ucomisd xmm2, xmm3
        const sin_k_neg = self.emitJccReloc(0x2, .code_offset, 0, 0); // jb
        self.emit8(0xF2);
        self.emit8(0x0F);
        self.emit8(0x58);
        self.emit8(0xD1); // addsd xmm2, 0.5
        const sin_k_done = self.emitJmpReloc(.code_offset, 0, 0);
        self.relocs[sin_k_neg].target_id = self.code_len;
        self.emit8(0xF2);
        self.emit8(0x0F);
        self.emit8(0x5C);
        self.emit8(0xD1); // subsd xmm2, 0.5
        self.relocs[sin_k_done].target_id = self.code_len;
        self.emit8(0xF2);
        self.emit8(0x48);
        self.emit8(0x0F);
        self.emit8(0x2C);
        self.emit8(0xC2); // cvttsd2si rax, xmm2
        self.emit8(0xF2);
        self.emit8(0x48);
        self.emit8(0x0F);
        self.emit8(0x2A);
        self.emit8(0xC8); // cvtsi2sd xmm1, rax
        emitXmmConst(self, 2, 2.0 * std.math.pi);
        self.emit8(0xF2);
        self.emit8(0x0F);
        self.emit8(0x59);
        self.emit8(0xCA); // mulsd xmm1, xmm2
        self.emit8(0xF2);
        self.emit8(0x0F);
        self.emit8(0x5C);
        self.emit8(0xC1); // subsd xmm0, xmm1

        // Fold [-pi, pi] into [-pi/2, pi/2]
        emitXmmConst(self, 1, std.math.pi * 0.5);
        emitXmmConst(self, 2, std.math.pi);
        self.emit8(0x66);
        self.emit8(0x0F);
        self.emit8(0x2E);
        self.emit8(0xC1); // ucomisd xmm0, pi/2
        const sin_chk_lo = self.emitJccReloc(0x6, .code_offset, 0, 0); // jbe
        // x = pi - x
        self.emit8(0xF2);
        self.emit8(0x0F);
        self.emit8(0x5C);
        self.emit8(0xD0); // subsd xmm2, xmm0
        self.emit8(0x66);
        self.emit8(0x0F);
        self.emit8(0x28);
        self.emit8(0xC2); // movapd xmm0, xmm2
        const sin_poly = self.emitJmpReloc(.code_offset, 0, 0);

        self.relocs[sin_chk_lo].target_id = self.code_len;
        emitXmmConst(self, 1, -std.math.pi * 0.5);
        self.emit8(0x66);
        self.emit8(0x0F);
        self.emit8(0x2E);
        self.emit8(0xC1); // ucomisd xmm0, -pi/2
        const sin_poly2 = self.emitJccReloc(0x3, .code_offset, 0, 0); // jae
        // x = -pi - x
        emitXmmConst(self, 2, -std.math.pi);
        self.emit8(0xF2);
        self.emit8(0x0F);
        self.emit8(0x5C);
        self.emit8(0xD0); // subsd xmm2, xmm0
        self.emit8(0x66);
        self.emit8(0x0F);
        self.emit8(0x28);
        self.emit8(0xC2); // movapd xmm0, xmm2

        const sin_poly_pos = self.code_len;
        self.relocs[sin_poly].target_id = sin_poly_pos;
        self.relocs[sin_poly2].target_id = sin_poly_pos;
        // Odd Taylor polynomial on [-pi/2, pi/2] (degree 17 -> full f64 accuracy)
        self.emit8(0x66);
        self.emit8(0x0F);
        self.emit8(0x28);
        self.emit8(0xC8); // movapd xmm1, xmm0
        self.emit8(0xF2);
        self.emit8(0x0F);
        self.emit8(0x59);
        self.emit8(0xC8); // mulsd xmm1, xmm0 (x^2)
        const coeffs = [_]f64{
            1.0 / 355687428096000.0,
            -1.0 / 1307674368000.0,
            1.0 / 6227020800.0,
            -1.0 / 39916800.0,
            1.0 / 362880.0,
            -1.0 / 5040.0,
            1.0 / 120.0,
            -1.0 / 6.0,
            1.0,
        };
        emitXmmConst(self, 2, coeffs[0]);
        for (coeffs[1..]) |c| {
            self.emit8(0xF2);
            self.emit8(0x0F);
            self.emit8(0x59);
            self.emit8(0xD1); // mulsd xmm2, xmm1
            emitXmmConst(self, 3, c);
            self.emit8(0xF2);
            self.emit8(0x0F);
            self.emit8(0x58);
            self.emit8(0xD3); // addsd xmm2, xmm3
        }
        self.emit8(0xF2);
        self.emit8(0x0F);
        self.emit8(0x59);
        self.emit8(0xC2); // mulsd xmm0, xmm2
        self.relocs[sin_nan].target_id = self.code_len;
        self.emit8(0x66);
        self.emit8(0x48);
        self.emit8(0x0F);
        self.emit8(0x7E);
        self.emit8(0xC0); // movq rax, xmm0
        self.emit8(0xC3);
    }

    fn emitMapRoutines(self: *IRCodegen) void {
        // Map struct (40B): [0]=len, [8]=cap, [16]=entries_ptr, [24]=flags (bit0=str_key), [32]=load_count
        // Entry (24B): [0]=state (0=empty,1=occ,2=tomb), [8]=key, [16]=val

        // Internal hash helper: (rdi=key, rsi=flags) -> rax=hash (clobbers rcx, r8)
        const map_hash_off = self.code_len;
        self.emit8(0x48);
        self.emit8(0xF7);
        self.emit8(0xC6);
        self.emit32(1); // test esi, 1
        const mh_str = self.emitJccReloc(0x5, .code_offset, 0, 0);
        // Int splitmix64 keyed with per-process CSPRNG secret [DATA_VADDR + 0x70]
        self.movRegReg(0, 7);
        self.mov64imm(8, DATA_VADDR);
        self.emit8(0x49);
        self.emit8(0x33);
        self.emit8(0x40);
        self.emit8(0x70); // xor rax, [r8 + 0x70]
        self.movRegReg(1, 0);
        self.emit8(0x48);
        self.emit8(0xC1);
        self.emit8(0xE9);
        self.emit8(30);
        self.emit8(0x48);
        self.emit8(0x31);
        self.emit8(0xC8);
        self.mov64imm(8, 0xbf58476d1ce4e5b9);
        self.emit8(0x49);
        self.emit8(0x0F);
        self.emit8(0xAF);
        self.emit8(0xC0);
        self.movRegReg(1, 0);
        self.emit8(0x48);
        self.emit8(0xC1);
        self.emit8(0xE9);
        self.emit8(27);
        self.emit8(0x48);
        self.emit8(0x31);
        self.emit8(0xC8);
        self.mov64imm(8, 0x94d049bb133111eb);
        self.emit8(0x49);
        self.emit8(0x0F);
        self.emit8(0xAF);
        self.emit8(0xC0);
        self.movRegReg(1, 0);
        self.emit8(0x48);
        self.emit8(0xC1);
        self.emit8(0xE9);
        self.emit8(31);
        self.emit8(0x48);
        self.emit8(0x31);
        self.emit8(0xC8);
        self.emit8(0xC3);
        // String FNV-1a seeded with per-process CSPRNG secret (HashDoS resistant)
        self.relocs[mh_str].target_id = self.code_len;
        self.emitPtrTrap(7);
        self.emit8(0x48);
        self.emit8(0x8B);
        self.emit8(0x4F);
        self.emit8(0xF8); // rcx = len
        self.mov64imm(0, 0xcbf29ce484222325);
        self.mov64imm(8, DATA_VADDR);
        self.emit8(0x49);
        self.emit8(0x33);
        self.emit8(0x40);
        self.emit8(0x70); // xor rax, [r8 + 0x70]
        self.mov64imm(8, 0x100000001b3);
        const mh_sloop = self.code_len;
        self.emit8(0x48);
        self.emit8(0x85);
        self.emit8(0xC9);
        const mh_sdone = self.emitJccReloc(0x4, .code_offset, 0, 0);
        self.emit8(0x32);
        self.emit8(0x07); // xor al, [rdi]
        self.emit8(0x49);
        self.emit8(0x0F);
        self.emit8(0xAF);
        self.emit8(0xC0); // imul rax, r8
        self.emit8(0x48);
        self.emit8(0xFF);
        self.emit8(0xC7);
        self.emit8(0x48);
        self.emit8(0xFF);
        self.emit8(0xC9);
        _ = self.emitJmpReloc(.code_offset, mh_sloop, 0);
        self.relocs[mh_sdone].target_id = self.code_len;
        self.emit8(0xC3);

        // Internal key_eq helper: (rdi=k1, rsi=k2, rdx=flags) -> rax=1/0
        const map_eq_off = self.code_len;
        self.emit8(0x48);
        self.emit8(0x39);
        self.emit8(0xF7); // cmp rdi, rsi
        const me_same = self.emitJccReloc(0x4, .code_offset, 0, 0);
        self.emit8(0x48);
        self.emit8(0xF7);
        self.emit8(0xC2);
        self.emit32(1); // test edx, 1
        const me_false_fast = self.emitJccReloc(0x4, .code_offset, 0, 0); // int keys differed
        self.emitPtrTrap(7);
        self.emitPtrTrap(6);
        self.emit8(0x48);
        self.emit8(0x8B);
        self.emit8(0x4F);
        self.emit8(0xF8);
        self.emit8(0x48);
        self.emit8(0x3B);
        self.emit8(0x4E);
        self.emit8(0xF8);
        const me_false_len = self.emitJccReloc(0x5, .code_offset, 0, 0);
        self.emit8(0x48);
        self.emit8(0x85);
        self.emit8(0xC9);
        const me_true_empty = self.emitJccReloc(0x4, .code_offset, 0, 0);
        self.emit8(0xFC);
        self.emit8(0xF3);
        self.emit8(0xA6);
        const me_false_cmp = self.emitJccReloc(0x5, .code_offset, 0, 0);
        self.relocs[me_same].target_id = self.code_len;
        self.relocs[me_true_empty].target_id = self.code_len;
        self.mov64imm(0, 1);
        self.emit8(0xC3);
        const me_false_pos = self.code_len;
        self.relocs[me_false_fast].target_id = me_false_pos;
        self.relocs[me_false_len].target_id = me_false_pos;
        self.relocs[me_false_cmp].target_id = me_false_pos;
        self.xorReg(0, 0);
        self.emit8(0xC3);

        // ── __lir_sha256(rdi = data, rsi = len, rdx = out, rcx = K) -> void ──
        // The native backend is freestanding (no libc, no loader), so SHA-256
        // ships as a precompiled position-independent machine-code blob copied
        // in verbatim (see sha256_blob.zig). K was reserved in rodata during
        // compile() setup and is passed in rcx by every call site.
        self.sha256_offset = self.code_len;
        for (sha256_blob.sha256_code) |b| self.emit8(b);

        // ── __lir_map_new(rdi = flags) -> rax = map_ptr ─────────
        self.map_new_offset = self.code_len;
        self.pushReg(3);
        self.pushReg(12);
        self.pushReg(13); // 3 pushes -> 16B aligned
        self.movRegReg(12, 7);
        self.mov64imm(7, 40);
        self.emitCallReloc(.malloc_fn, 0);
        self.emitTestRegZeroTrap(0);
        self.movRegReg(3, 0);
        self.mov64imm(7, 16 * 24);
        self.emitCallReloc(.malloc_fn, 0);
        self.emitTestRegZeroTrap(0);
        self.movRegReg(13, 0);
        self.movRegReg(7, 13);
        self.mov64imm(1, (16 * 24) / 8);
        self.emitByteZeroQwords();
        self.emit8(0x48);
        self.emit8(0xC7);
        self.emit8(0x03);
        self.emit32(0); // len = 0
        self.emit8(0x48);
        self.emit8(0xC7);
        self.emit8(0x43);
        self.emit8(8);
        self.emit32(16); // cap = 16
        self.emit8(0x4C);
        self.emit8(0x89);
        self.emit8(0x6B);
        self.emit8(16); // entries_ptr = r13
        self.emit8(0x4C);
        self.emit8(0x89);
        self.emit8(0x63);
        self.emit8(24); // flags = r12
        self.emit8(0x48);
        self.emit8(0xC7);
        self.emit8(0x43);
        self.emit8(32);
        self.emit32(0); // load_count = 0
        self.movRegReg(0, 3);
        self.popReg(13);
        self.popReg(12);
        self.popReg(3);
        self.emit8(0xC3);

        // Internal find_entry: (rdi=m, rsi=key) -> rax=entry_ptr or 0
        const map_find_off = self.code_len;
        self.emitPtrTrap(7);
        self.pushReg(3);
        self.pushReg(12);
        self.pushReg(13);
        self.pushReg(14);
        self.pushReg(15); // 5 pushes
        self.subRspImm(16); // [rsp]=step, [rsp+8]=entry
        self.movRegReg(3, 7); // rbx = m
        self.movRegReg(12, 6); // r12 = key
        self.emit8(0x4C);
        self.emit8(0x8B);
        self.emit8(0x73);
        self.emit8(8); // r14 = cap
        self.emit8(0x4D);
        self.emit8(0x85);
        self.emit8(0xF6);
        const mf_ret0 = self.emitJccReloc(0x4, .code_offset, 0, 0);
        self.emit8(0x49);
        self.emit8(0xFF);
        self.emit8(0xCE); // r14 = cap - 1 (mask)
        self.emit8(0x4C);
        self.emit8(0x8B);
        self.emit8(0x7B);
        self.emit8(16); // r15 = entries_ptr
        self.movRegReg(7, 12);
        self.emit8(0x48);
        self.emit8(0x8B);
        self.emit8(0x73);
        self.emit8(24); // rsi = flags
        _ = self.addReloc(.{ .kind = .call32, .opcode_pos = self.code_len, .instr_len = 5, .target_kind = .code_offset, .target_id = map_hash_off });
        self.emit8(0xE8);
        self.emit32(0);
        self.movRegReg(13, 0); // r13 = hash
        self.emit8(0x48);
        self.emit8(0xC7);
        self.emit8(0x04);
        self.emit8(0x24);
        self.emit32(0); // step = 0
        const mf_loop = self.code_len;
        self.emit8(0x48);
        self.emit8(0x8B);
        self.emit8(0x04);
        self.emit8(0x24); // rax = step
        self.emit8(0x4C);
        self.emit8(0x39);
        self.emit8(0xF0); // cmp rax, mask
        const mf_not_found1 = self.emitJccReloc(0x7, .code_offset, 0, 0); // ja
        self.emit8(0x4C);
        self.emit8(0x01);
        self.emit8(0xE8); // rax += hash
        self.emit8(0x4C);
        self.emit8(0x21);
        self.emit8(0xF0); // rax &= mask
        self.emit8(0x48);
        self.emit8(0x6B);
        self.emit8(0xC0);
        self.emit8(24); // rax *= 24
        self.emit8(0x4C);
        self.emit8(0x01);
        self.emit8(0xF8); // rax += entries
        self.emit8(0x48);
        self.emit8(0x89);
        self.emit8(0x44);
        self.emit8(0x24);
        self.emit8(8); // [rsp+8] = entry
        self.emit8(0x48);
        self.emit8(0x8B);
        self.emit8(0x08); // rcx = state
        self.emit8(0x48);
        self.emit8(0x85);
        self.emit8(0xC9);
        const mf_not_found2 = self.emitJccReloc(0x4, .code_offset, 0, 0);
        self.emitCmpRegImm32(1, 1);
        const mf_next = self.emitJccReloc(0x5, .code_offset, 0, 0); // tombstone (2)
        self.emit8(0x48);
        self.emit8(0x8B);
        self.emit8(0x78);
        self.emit8(8); // rdi = entry.key
        self.movRegReg(6, 12); // rsi = key
        self.emit8(0x48);
        self.emit8(0x8B);
        self.emit8(0x53);
        self.emit8(24); // rdx = flags
        _ = self.addReloc(.{ .kind = .call32, .opcode_pos = self.code_len, .instr_len = 5, .target_kind = .code_offset, .target_id = map_eq_off });
        self.emit8(0xE8);
        self.emit32(0);
        self.emit8(0x48);
        self.emit8(0x85);
        self.emit8(0xC0);
        const mf_found = self.emitJccReloc(0x5, .code_offset, 0, 0);
        self.relocs[mf_next].target_id = self.code_len;
        self.emit8(0x48);
        self.emit8(0xFF);
        self.emit8(0x04);
        self.emit8(0x24); // inc step
        _ = self.emitJmpReloc(.code_offset, mf_loop, 0);
        self.relocs[mf_found].target_id = self.code_len;
        self.emit8(0x48);
        self.emit8(0x8B);
        self.emit8(0x44);
        self.emit8(0x24);
        self.emit8(8); // rax = entry
        const mf_done = self.emitJmpReloc(.code_offset, 0, 0);
        const mf_nf_pos = self.code_len;
        self.relocs[mf_ret0].target_id = mf_nf_pos;
        self.relocs[mf_not_found1].target_id = mf_nf_pos;
        self.relocs[mf_not_found2].target_id = mf_nf_pos;
        self.xorReg(0, 0);
        self.relocs[mf_done].target_id = self.code_len;
        self.addRspImm(16);
        self.popReg(15);
        self.popReg(14);
        self.popReg(13);
        self.popReg(12);
        self.popReg(3);
        self.emit8(0xC3);

        // ── __lir_map_get(rdi = m, rsi = key) -> rax = val ──────
        self.map_get_offset = self.code_len;
        _ = self.addReloc(.{ .kind = .call32, .opcode_pos = self.code_len, .instr_len = 5, .target_kind = .code_offset, .target_id = map_find_off });
        self.emit8(0xE8);
        self.emit32(0);
        self.emit8(0x48);
        self.emit8(0x85);
        self.emit8(0xC0);
        self.emit8(0x74);
        self.emit8(0x04); // jz +4
        self.emit8(0x48);
        self.emit8(0x8B);
        self.emit8(0x40);
        self.emit8(16); // mov rax, [rax+16]
        self.emit8(0xC3);

        // ── __lir_map_has(rdi = m, rsi = key) -> rax = 0/1 ──────
        self.map_has_offset = self.code_len;
        _ = self.addReloc(.{ .kind = .call32, .opcode_pos = self.code_len, .instr_len = 5, .target_kind = .code_offset, .target_id = map_find_off });
        self.emit8(0xE8);
        self.emit32(0);
        self.emit8(0x48);
        self.emit8(0x85);
        self.emit8(0xC0);
        self.emit8(0x0F);
        self.emit8(0x95);
        self.emit8(0xC0);
        self.emit8(0x48);
        self.emit8(0x0F);
        self.emit8(0xB6);
        self.emit8(0xC0);
        self.emit8(0xC3);

        // ── __lir_map_del(rdi = m, rsi = key) -> rax = 0/1 ──────
        self.map_del_offset = self.code_len;
        self.pushReg(7); // save m, keeps 16B aligned
        _ = self.addReloc(.{ .kind = .call32, .opcode_pos = self.code_len, .instr_len = 5, .target_kind = .code_offset, .target_id = map_find_off });
        self.emit8(0xE8);
        self.emit32(0);
        self.popReg(7);
        self.emit8(0x48);
        self.emit8(0x85);
        self.emit8(0xC0);
        const md_miss = self.emitJccReloc(0x4, .code_offset, 0, 0);
        self.emit8(0x48);
        self.emit8(0xC7);
        self.emit8(0x00);
        self.emit32(2); // state = tombstone (2)
        self.emit8(0x48);
        self.emit8(0xFF);
        self.emit8(0x0F); // dec qword [rdi] (len)
        self.mov64imm(0, 1);
        self.emit8(0xC3);
        self.relocs[md_miss].target_id = self.code_len;
        self.xorReg(0, 0);
        self.emit8(0xC3);

        // ── __lir_map_set(rdi = m, rsi = key, rdx = val) -> rax = m
        self.map_set_offset = self.code_len;
        self.emitPtrTrap(7);
        self.pushReg(3);
        self.pushReg(12);
        self.pushReg(13);
        self.pushReg(14);
        self.pushReg(15); // 5 pushes -> 16B aligned
        self.subRspImm(32); // [rsp]=hash, [rsp+8]=first_tomb, [rsp+16]=new_cap, [rsp+24]=new_entries
        self.movRegReg(3, 7); // rbx = m
        self.movRegReg(12, 6); // r12 = key
        self.movRegReg(13, 2); // r13 = val

        // Check rehash: (load_count + 1) * 2 >= cap
        self.emit8(0x48);
        self.emit8(0x8B);
        self.emit8(0x43);
        self.emit8(32);
        self.emit8(0x48);
        self.emit8(0xFF);
        self.emit8(0xC0);
        self.emit8(0x48);
        self.emit8(0xD1);
        self.emit8(0xE0); // shl rax, 1
        self.emit8(0x48);
        self.emit8(0x3B);
        self.emit8(0x43);
        self.emit8(8);
        const ms_no_rehash = self.emitJccReloc(0x2, .code_offset, 0, 0); // jb

        // new_cap = if (len * 2 >= cap) cap * 2 else cap
        self.emit8(0x48);
        self.emit8(0x8B);
        self.emit8(0x43);
        self.emit8(0);
        self.emit8(0x48);
        self.emit8(0xD1);
        self.emit8(0xE0);
        self.emit8(0x4C);
        self.emit8(0x8B);
        self.emit8(0x73);
        self.emit8(8); // r14 = old_cap
        self.emit8(0x4C);
        self.emit8(0x39);
        self.emit8(0xF0);
        const ms_keep_cap = self.emitJccReloc(0x2, .code_offset, 0, 0);
        self.emit8(0x49);
        self.emit8(0xD1);
        self.emit8(0xE6); // r14 *= 2
        self.relocs[ms_keep_cap].target_id = self.code_len;
        self.emit8(0x4C);
        self.emit8(0x89);
        self.emit8(0x74);
        self.emit8(0x24);
        self.emit8(16); // [rsp+16] = new_cap
        self.emit8(0x49);
        self.emit8(0x6B);
        self.emit8(0xFE);
        self.emit8(24); // rdi = new_cap * 24
        self.emitCallReloc(.malloc_fn, 0);
        self.emitTestRegZeroTrap(0);
        self.emit8(0x48);
        self.emit8(0x89);
        self.emit8(0x44);
        self.emit8(0x24);
        self.emit8(24); // [rsp+24] = new_entries
        self.movRegReg(7, 0);
        self.emit8(0x48);
        self.emit8(0x8B);
        self.emit8(0x4C);
        self.emit8(0x24);
        self.emit8(16);
        self.emit8(0x48);
        self.emit8(0x6B);
        self.emit8(0xC9);
        self.emit8(3); // rcx = new_cap * 3 qwords
        self.emitByteZeroQwords();

        // Re-insert active entries from old_entries into new_entries
        self.emit8(0x4C);
        self.emit8(0x8B);
        self.emit8(0x7B);
        self.emit8(16); // r15 = old_entries
        self.emit8(0x4C);
        self.emit8(0x8B);
        self.emit8(0x73);
        self.emit8(8); // r14 = old_cap
        const ms_re_loop = self.code_len;
        self.emit8(0x4D);
        self.emit8(0x85);
        self.emit8(0xF6);
        const ms_re_done = self.emitJccReloc(0x4, .code_offset, 0, 0);
        self.emit8(0x49);
        self.emit8(0xFF);
        self.emit8(0xCE); // dec r14
        self.emit8(0x49);
        self.emit8(0x83);
        self.emit8(0x3F);
        self.emit8(1); // cmp qword [r15], 1
        const ms_re_skip = self.emitJccReloc(0x5, .code_offset, 0, 0);
        self.emit8(0x49);
        self.emit8(0x8B);
        self.emit8(0x7F);
        self.emit8(8); // rdi = old.key
        self.emit8(0x48);
        self.emit8(0x8B);
        self.emit8(0x73);
        self.emit8(24); // rsi = flags
        _ = self.addReloc(.{ .kind = .call32, .opcode_pos = self.code_len, .instr_len = 5, .target_kind = .code_offset, .target_id = map_hash_off });
        self.emit8(0xE8);
        self.emit32(0);
        self.emit8(0x48);
        self.emit8(0x8B);
        self.emit8(0x4C);
        self.emit8(0x24);
        self.emit8(16); // rcx = new_cap
        self.emit8(0x48);
        self.emit8(0xFF);
        self.emit8(0xC9); // rcx = new_mask
        self.emit8(0x4C);
        self.emit8(0x8B);
        self.emit8(0x4C);
        self.emit8(0x24);
        self.emit8(24); // r9 = new_entries
        const ms_re_probe = self.code_len;
        self.emit8(0x48);
        self.emit8(0x21);
        self.emit8(0xC8); // rax &= mask
        self.emit8(0x48);
        self.emit8(0x6B);
        self.emit8(0xD0);
        self.emit8(24); // rdx = idx * 24
        self.emit8(0x49);
        self.emit8(0x83);
        self.emit8(0x3C);
        self.emit8(0x11);
        self.emit8(0); // cmp qword [r9+rdx], 0
        const ms_re_slot = self.emitJccReloc(0x4, .code_offset, 0, 0);
        self.emit8(0x48);
        self.emit8(0xFF);
        self.emit8(0xC0);
        _ = self.emitJmpReloc(.code_offset, ms_re_probe, 0);
        self.relocs[ms_re_slot].target_id = self.code_len;
        self.emit8(0x49);
        self.emit8(0xC7);
        self.emit8(0x04);
        self.emit8(0x11);
        self.emit32(1); // state = 1
        self.emit8(0x4D);
        self.emit8(0x8B);
        self.emit8(0x47);
        self.emit8(8);
        self.emit8(0x4D);
        self.emit8(0x89);
        self.emit8(0x44);
        self.emit8(0x11);
        self.emit8(8); // key
        self.emit8(0x4D);
        self.emit8(0x8B);
        self.emit8(0x47);
        self.emit8(16);
        self.emit8(0x4D);
        self.emit8(0x89);
        self.emit8(0x44);
        self.emit8(0x11);
        self.emit8(16); // val
        self.relocs[ms_re_skip].target_id = self.code_len;
        self.emit8(0x49);
        self.emit8(0x83);
        self.emit8(0xC7);
        self.emit8(24);
        _ = self.emitJmpReloc(.code_offset, ms_re_loop, 0);
        self.relocs[ms_re_done].target_id = self.code_len;
        self.emit8(0x48);
        self.emit8(0x8B);
        self.emit8(0x7B);
        self.emit8(16); // free(old_entries)
        self.emitCallReloc(.free_fn, 0);
        self.emit8(0x48);
        self.emit8(0x8B);
        self.emit8(0x44);
        self.emit8(0x24);
        self.emit8(16);
        self.emit8(0x48);
        self.emit8(0x89);
        self.emit8(0x43);
        self.emit8(8); // cap = new_cap
        self.emit8(0x48);
        self.emit8(0x8B);
        self.emit8(0x44);
        self.emit8(0x24);
        self.emit8(24);
        self.emit8(0x48);
        self.emit8(0x89);
        self.emit8(0x43);
        self.emit8(16); // entries_ptr = new_entries
        self.emit8(0x48);
        self.emit8(0x8B);
        self.emit8(0x03);
        self.emit8(0x48);
        self.emit8(0x89);
        self.emit8(0x43);
        self.emit8(32); // load_count = len

        self.relocs[ms_no_rehash].target_id = self.code_len;
        self.movRegReg(7, 12);
        self.emit8(0x48);
        self.emit8(0x8B);
        self.emit8(0x73);
        self.emit8(24);
        _ = self.addReloc(.{ .kind = .call32, .opcode_pos = self.code_len, .instr_len = 5, .target_kind = .code_offset, .target_id = map_hash_off });
        self.emit8(0xE8);
        self.emit32(0);
        self.emit8(0x48);
        self.emit8(0x89);
        self.emit8(0x04);
        self.emit8(0x24); // [rsp] = hash
        self.emit8(0x48);
        self.emit8(0xC7);
        self.emit8(0x44);
        self.emit8(0x24);
        self.emit8(8);
        self.emit32(0); // [rsp+8] = first_tomb = 0
        self.emit8(0x4C);
        self.emit8(0x8B);
        self.emit8(0x73);
        self.emit8(8);
        self.emit8(0x49);
        self.emit8(0xFF);
        self.emit8(0xCE); // r14 = cap - 1
        self.xorReg(15, 15); // r15 = step
        const ms_ploop = self.code_len;
        self.emit8(0x48);
        self.emit8(0x8B);
        self.emit8(0x04);
        self.emit8(0x24);
        self.emit8(0x4C);
        self.emit8(0x01);
        self.emit8(0xF8); // hash + step
        self.emit8(0x4C);
        self.emit8(0x21);
        self.emit8(0xF0); // & mask
        self.emit8(0x48);
        self.emit8(0x6B);
        self.emit8(0xC0);
        self.emit8(24);
        self.emit8(0x48);
        self.emit8(0x03);
        self.emit8(0x43);
        self.emit8(16); // rax = entry_ptr
        self.emit8(0x48);
        self.emit8(0x89);
        self.emit8(0x44);
        self.emit8(0x24);
        self.emit8(24); // save entry_ptr
        self.emit8(0x48);
        self.emit8(0x8B);
        self.emit8(0x08); // rcx = state
        self.emit8(0x48);
        self.emit8(0x85);
        self.emit8(0xC9);
        const ms_empty = self.emitJccReloc(0x4, .code_offset, 0, 0);
        self.emitCmpRegImm32(1, 2);
        const ms_tomb = self.emitJccReloc(0x4, .code_offset, 0, 0);
        // state == 1: compare key
        self.emit8(0x48);
        self.emit8(0x8B);
        self.emit8(0x78);
        self.emit8(8);
        self.movRegReg(6, 12);
        self.emit8(0x48);
        self.emit8(0x8B);
        self.emit8(0x53);
        self.emit8(24);
        _ = self.addReloc(.{ .kind = .call32, .opcode_pos = self.code_len, .instr_len = 5, .target_kind = .code_offset, .target_id = map_eq_off });
        self.emit8(0xE8);
        self.emit32(0);
        self.emit8(0x48);
        self.emit8(0x85);
        self.emit8(0xC0);
        const ms_overwrite = self.emitJccReloc(0x5, .code_offset, 0, 0);
        const ms_next_step = self.code_len;
        self.emit8(0x49);
        self.emit8(0xFF);
        self.emit8(0xC7);
        _ = self.emitJmpReloc(.code_offset, ms_ploop, 0);

        self.relocs[ms_tomb].target_id = self.code_len;
        self.emit8(0x48);
        self.emit8(0x83);
        self.emit8(0x7C);
        self.emit8(0x24);
        self.emit8(8);
        self.emit8(0); // cmp qword [rsp+8], 0
        _ = self.emitJccReloc(0x5, .code_offset, ms_next_step, 0);
        self.emit8(0x48);
        self.emit8(0x89);
        self.emit8(0x44);
        self.emit8(0x24);
        self.emit8(8); // first_tomb = entry_ptr
        _ = self.emitJmpReloc(.code_offset, ms_next_step, 0);

        // Overwrite existing entry
        self.relocs[ms_overwrite].target_id = self.code_len;
        self.emit8(0x48);
        self.emit8(0x8B);
        self.emit8(0x44);
        self.emit8(0x24);
        self.emit8(24);
        self.emit8(0x4C);
        self.emit8(0x89);
        self.emit8(0x68);
        self.emit8(16); // [entry+16] = r13
        const ms_done1 = self.emitJmpReloc(.code_offset, 0, 0);

        // Empty slot reached: insert into first_tomb or empty entry
        self.relocs[ms_empty].target_id = self.code_len;
        self.emit8(0x48);
        self.emit8(0x8B);
        self.emit8(0x4C);
        self.emit8(0x24);
        self.emit8(8);
        self.emit8(0x48);
        self.emit8(0x85);
        self.emit8(0xC9);
        const ms_use_empty = self.emitJccReloc(0x4, .code_offset, 0, 0);
        self.movRegReg(0, 1);
        const ms_write_new = self.emitJmpReloc(.code_offset, 0, 0);
        self.relocs[ms_use_empty].target_id = self.code_len;
        self.emit8(0x48);
        self.emit8(0xFF);
        self.emit8(0x43);
        self.emit8(32); // inc load_count
        self.relocs[ms_write_new].target_id = self.code_len;
        self.emit8(0x48);
        self.emit8(0xC7);
        self.emit8(0x00);
        self.emit32(1); // state = 1
        self.emit8(0x4C);
        self.emit8(0x89);
        self.emit8(0x60);
        self.emit8(8); // key = r12
        self.emit8(0x4C);
        self.emit8(0x89);
        self.emit8(0x68);
        self.emit8(16); // val = r13
        self.emit8(0x48);
        self.emit8(0xFF);
        self.emit8(0x03); // inc len

        self.relocs[ms_done1].target_id = self.code_len;
        self.movRegReg(0, 3);
        self.addRspImm(32);
        self.popReg(15);
        self.popReg(14);
        self.popReg(13);
        self.popReg(12);
        self.popReg(3);
        self.emit8(0xC3);
    }

    fn emitChanRoutines(self: *IRCodegen) void {
        // Channel struct (56B): [0]=lock, [8]=cap, [16]=len, [24]=head, [32]=tail, [40]=closed, [48]=buf_ptr

        // ── __lir_chan_new(rdi = cap) -> rax = chan_ptr ─────────
        self.chan_new_offset = self.code_len;
        self.pushReg(3);
        self.pushReg(12);
        self.pushReg(13); // 3 pushes -> 16B aligned
        self.emitCmpRegImm32(7, 1);
        self.emit8(0x7D);
        self.emit8(0x05); // jge +5
        self.mov64imm(7, 1);
        self.mov64imm(11, @as(u64, 1) << 24);
        self.emit8(0x4C);
        self.emit8(0x39);
        self.emit8(0xDF);
        const cn_ok = self.emitJccReloc(0x6, .code_offset, 0, 0);
        self.emit8(0x0F);
        self.emit8(0x0B);
        self.relocs[cn_ok].target_id = self.code_len;
        self.movRegReg(3, 7); // rbx = cap
        self.mov64imm(7, 56);
        self.emitCallReloc(.malloc_fn, 0);
        self.emitTestRegZeroTrap(0);
        self.movRegReg(12, 0);
        self.movRegReg(7, 3);
        self.emit8(0x48);
        self.emit8(0xC1);
        self.emit8(0xE7);
        self.emit8(0x03); // cap * 8
        self.emitCallReloc(.malloc_fn, 0);
        self.emitTestRegZeroTrap(0);
        self.movRegReg(13, 0);
        self.emit8(0x49);
        self.emit8(0xC7);
        self.emit8(0x04);
        self.emit8(0x24);
        self.emit32(0); // lock = 0
        self.emit8(0x49);
        self.emit8(0x89);
        self.emit8(0x5C);
        self.emit8(0x24);
        self.emit8(8); // cap = rbx
        self.emit8(0x49);
        self.emit8(0xC7);
        self.emit8(0x44);
        self.emit8(0x24);
        self.emit8(16);
        self.emit32(0); // len = 0
        self.emit8(0x49);
        self.emit8(0xC7);
        self.emit8(0x44);
        self.emit8(0x24);
        self.emit8(24);
        self.emit32(0); // head = 0
        self.emit8(0x49);
        self.emit8(0xC7);
        self.emit8(0x44);
        self.emit8(0x24);
        self.emit8(32);
        self.emit32(0); // tail = 0
        self.emit8(0x49);
        self.emit8(0xC7);
        self.emit8(0x44);
        self.emit8(0x24);
        self.emit8(40);
        self.emit32(0); // closed = 0
        self.emit8(0x4D);
        self.emit8(0x89);
        self.emit8(0x6C);
        self.emit8(0x24);
        self.emit8(48); // buf_ptr = r13
        self.movRegReg(0, 12);
        self.popReg(13);
        self.popReg(12);
        self.popReg(3);
        self.emit8(0xC3);

        // ── __lir_chan_send(rdi = chan, rsi = val) -> rax = 0/-1 ─
        self.chan_send_offset = self.code_len;
        self.emitPtrTrap(7);
        const cs_spin = self.code_len;
        self.emit8(0xB8);
        self.emit32(1);
        self.emit8(0x87);
        self.emit8(0x07); // xchg [rdi], eax
        self.emit8(0x85);
        self.emit8(0xC0);
        const cs_got = self.emitJccReloc(0x4, .code_offset, 0, 0);
        self.emit8(0xF3);
        self.emit8(0x90); // pause
        _ = self.emitJmpReloc(.code_offset, cs_spin, 0);
        self.relocs[cs_got].target_id = self.code_len;
        self.emit8(0x48);
        self.emit8(0x83);
        self.emit8(0x7F);
        self.emit8(40);
        self.emit8(0); // cmp qword [rdi+40], 0
        const cs_closed = self.emitJccReloc(0x5, .code_offset, 0, 0);
        self.emit8(0x48);
        self.emit8(0x8B);
        self.emit8(0x47);
        self.emit8(16); // len
        self.emit8(0x48);
        self.emit8(0x3B);
        self.emit8(0x47);
        self.emit8(8); // cmp len, cap
        const cs_full = self.emitJccReloc(0x3, .code_offset, 0, 0); // jae
        self.emit8(0x48);
        self.emit8(0x8B);
        self.emit8(0x57);
        self.emit8(32); // rdx = tail
        self.emit8(0x4C);
        self.emit8(0x8B);
        self.emit8(0x47);
        self.emit8(48); // r8 = buf_ptr
        self.emit8(0x49);
        self.emit8(0x89);
        self.emit8(0x34);
        self.emit8(0xD0); // [r8 + rdx*8] = rsi
        self.emit8(0x48);
        self.emit8(0xFF);
        self.emit8(0xC2);
        self.emit8(0x48);
        self.emit8(0x3B);
        self.emit8(0x57);
        self.emit8(8);
        self.emit8(0x72);
        self.emit8(0x02);
        self.xorReg(2, 2);
        self.emit8(0x48);
        self.emit8(0x89);
        self.emit8(0x57);
        self.emit8(32);
        self.emit8(0x48);
        self.emit8(0xFF);
        self.emit8(0x47);
        self.emit8(16); // inc len
        self.emit8(0x48);
        self.emit8(0xC7);
        self.emit8(0x07);
        self.emit32(0); // unlock
        self.xorReg(0, 0);
        self.emit8(0xC3);
        self.relocs[cs_full].target_id = self.code_len;
        self.emit8(0x48);
        self.emit8(0xC7);
        self.emit8(0x07);
        self.emit32(0); // unlock
        self.pushReg(7);
        self.pushReg(6);
        self.mov64imm(0, 24); // SYS_sched_yield
        self.syscallInst();
        self.popReg(6);
        self.popReg(7);
        _ = self.emitJmpReloc(.code_offset, cs_spin, 0);
        self.relocs[cs_closed].target_id = self.code_len;
        self.emit8(0x48);
        self.emit8(0xC7);
        self.emit8(0x07);
        self.emit32(0);
        self.mov64imm(0, @bitCast(@as(i64, -1)));
        self.emit8(0xC3);

        // ── __lir_chan_recv(rdi = chan) -> rax = val ────────────
        self.chan_recv_offset = self.code_len;
        self.emitPtrTrap(7);
        const cr_spin = self.code_len;
        self.emit8(0xB8);
        self.emit32(1);
        self.emit8(0x87);
        self.emit8(0x07);
        self.emit8(0x85);
        self.emit8(0xC0);
        const cr_got = self.emitJccReloc(0x4, .code_offset, 0, 0);
        self.emit8(0xF3);
        self.emit8(0x90);
        _ = self.emitJmpReloc(.code_offset, cr_spin, 0);
        self.relocs[cr_got].target_id = self.code_len;
        self.emit8(0x48);
        self.emit8(0x83);
        self.emit8(0x7F);
        self.emit8(16);
        self.emit8(0); // cmp qword [rdi+16], 0
        const cr_empty = self.emitJccReloc(0x4, .code_offset, 0, 0);
        self.emit8(0x48);
        self.emit8(0x8B);
        self.emit8(0x57);
        self.emit8(24); // rdx = head
        self.emit8(0x4C);
        self.emit8(0x8B);
        self.emit8(0x47);
        self.emit8(48); // r8 = buf_ptr
        self.emit8(0x49);
        self.emit8(0x8B);
        self.emit8(0x04);
        self.emit8(0xD0); // rax = [r8 + rdx*8]
        self.emit8(0x49);
        self.emit8(0xC7);
        self.emit8(0x04);
        self.emit8(0xD0);
        self.emit32(0); // mov qword [r8 + rdx*8], 0 (scrub consumed slot)
        self.emit8(0x48);
        self.emit8(0xFF);
        self.emit8(0xC2);
        self.emit8(0x48);
        self.emit8(0x3B);
        self.emit8(0x57);
        self.emit8(8);
        self.emit8(0x72);
        self.emit8(0x02);
        self.xorReg(2, 2);
        self.emit8(0x48);
        self.emit8(0x89);
        self.emit8(0x57);
        self.emit8(24);
        self.emit8(0x48);
        self.emit8(0xFF);
        self.emit8(0x4F);
        self.emit8(16); // dec len
        self.emit8(0x48);
        self.emit8(0xC7);
        self.emit8(0x07);
        self.emit32(0); // unlock
        self.emit8(0xC3);
        self.relocs[cr_empty].target_id = self.code_len;
        self.emit8(0x48);
        self.emit8(0x83);
        self.emit8(0x7F);
        self.emit8(40);
        self.emit8(0); // closed?
        const cr_closed = self.emitJccReloc(0x5, .code_offset, 0, 0);
        self.emit8(0x48);
        self.emit8(0xC7);
        self.emit8(0x07);
        self.emit32(0); // unlock
        self.pushReg(7);
        self.mov64imm(0, 24);
        self.syscallInst();
        self.popReg(7);
        _ = self.emitJmpReloc(.code_offset, cr_spin, 0);
        self.relocs[cr_closed].target_id = self.code_len;
        self.emit8(0x48);
        self.emit8(0xC7);
        self.emit8(0x07);
        self.emit32(0);
        self.xorReg(0, 0);
        self.emit8(0xC3);
    }

    /// Data-page slot caching the CPU probe for `@gemm_f64`:
    /// 0 = not probed yet, 1 = AVX2 + FMA usable, 2 = use the scalar blob.
    /// Must not be one of the inline chunk-cache slots (0xC0..0xF8, 8 words,
    /// rewritten on every heap verification) or region_lock (0xA8) or
    /// free_ring_cursor (0xB0) — an earlier version put it at 0xD0 and the
    /// first chunk-cache verify overwrote the verdict with -1, silently
    /// forcing every call after the first onto the scalar blob.
    const GEMM_CPU_CACHE_SLOT: u64 = 0xB8;
    /// Data-page slot caching the @vnni_dot_u8_i8 probe:
    /// 0 = not probed yet, 1 = AVX-512_VNNI usable, 2 = use the scalar blob.
    /// Separate from 0xB8: AVX2+FMA does not imply AVX-512_VNNI.
    const VNNI_CPU_CACHE_SLOT: u64 = 0xBB;

    /// __lir_gemm_f64 — the AVX2/scalar dispatcher for `@gemm_f64`.
    ///
    /// Two precompiled kernel blobs ship (see `gemm_blob.zig`): an AVX2+FMA
    /// build and an SSE2 baseline build with zero VEX instructions. The CPUID
    /// check lives *here* in the emitter and not inside a blob, because a
    /// single blob carrying both paths behind a CPUID branch is not portable:
    /// LLVM emits VEX instructions in the prologue and for register moves even
    /// at `-mcpu=x86_64` (measured: 1141 VEX instructions before the first
    /// `cpuid` in the earlier single-blob version).
    ///
    /// The probe runs once and its verdict is cached in the data page at
    /// `DATA_VADDR + GEMM_CPU_CACHE_SLOT`. It checks all four things that must
    /// hold before `vfmadd231pd` may execute: CPUID leaf 1 ECX bit 27
    /// (OSXSAVE), bit 28 (AVX), XGETBV(0) XCR0 bits 1+2 (the OS enabled XMM
    /// and YMM state — easy to forget and a #UD when missed), leaf 1 ECX bit
    /// 12 (FMA), and leaf 7 subleaf 0 EBX bit 5 (AVX2).
    ///
    /// On the cold path the six argument registers and rbx are saved across
    /// CPUID (which clobbers rax, rbx, rcx, rdx) and restored before the
    /// tail-jump, so the blob sees the caller's arguments exactly as the call
    /// site left them: rdi, rsi, rdx, rcx, r8, r9, with `flags` still at
    /// [rsp + 8]. The routine touches only volatile registers otherwise (r10,
    /// r11) and leaves rsp untouched, so `jmp` into a blob has the same frame
    /// layout a direct `call` would have.
    ///
    /// Both blobs are position-independent with zero `.text` relocations, so
    /// copying them verbatim is the whole job; the dispatcher reaches each by
    /// a relative jump patched after both are emitted. A displacement between
    /// two points inside this routine is stable across short-jump relaxation
    /// because there are no relaxable relocations in the region.
    fn emitGemmBlobRoutine(self: *IRCodegen) void {
        self.emitAvx2DispatchRoutine(gemm_blob.gemm_avx2_text, gemm_blob.gemm_scalar_text, &self.gemm_f64_offset);
    }

    /// __lir_vnni_dot_u8_i8 — the AVX-512_VNNI/scalar dispatcher for
    /// `@vnni_dot_u8_i8`.
    ///
    /// Same two-blob split as @gemm_f64 (see gemm_blob.zig): an AVX-512_VNNI
    /// blob and an SSE2-baseline blob with zero VEX/EVEX instructions. The
    /// probe is the AVX2 one plus the two AVX-512 bits it needs: XCR0 must
    /// enable opmask/ZMM_Hi256/Hi16_ZMM (bits 5,6,7 in addition to 1,2),
    /// leaf 7 EBX bit 16 must report AVX512F and leaf 7 EDX bit 11 must
    /// report AVX512_VNNI. The verdict is cached in DATA_VADDR + 0xBB
    /// (1 = AVX-512_VNNI usable, 2 = scalar), separate from the AVX2/FMA
    /// cache at 0xB8 because the feature sets differ.
    fn emitVnniDotBlobRoutine(self: *IRCodegen) void {
        self.vnni_dot_offset = self.code_len;

        var patch_pos: [8]u32 = undefined;
        var patch_to: [8]u32 = undefined;
        var patch_n: usize = 0;
        const add_patch = struct {
            fn add(p: *[8]u32, t: *[8]u32, n: *usize, pos: u32, target: u32) void {
                p[n.*] = pos;
                t[n.*] = target;
                n.* += 1;
            }
        }.add;

        // ── fast path: cached verdict ───────────────────────────────────
        self.mov64imm(10, DATA_VADDR + VNNI_CPU_CACHE_SLOT);
        self.emitMemLoadDisp(11, 10, 0); // r11 = cache slot
        self.emitRex(11, 11);
        self.emit8(0x85); // test r11, r11
        self.emitModRM(3, 11, 11);
        const jz_probe_pos = self.emitJcc32Fixed(0x4); // jz → probe
        self.emit8(0x49); // cmp r11, 1
        self.emit8(0x83);
        self.emitModRM(3, 7, 11);
        self.emit8(1);
        const je_vnni_cached_pos = self.emitJcc32Fixed(0x4); // je → avx512 blob
        const jmp_scalar_cached_pos = self.emitJmp32Fixed();

        // ── cold path: probe once ───────────────────────────────────────
        const probe = self.code_len;
        add_patch(&patch_pos, &patch_to, &patch_n, jz_probe_pos, probe);

        self.pushReg(7); // rdi
        self.pushReg(6); // rsi
        self.pushReg(2); // rdx
        self.pushReg(1); // rcx
        self.pushReg(8); // r8
        self.pushReg(9); // r9
        self.pushReg(3); // rbx — cpuid clobbers it

        // Default verdict: scalar (2).
        self.mov64imm(11, 2);

        // CPUID leaf 0: does leaf 7 exist at all?
        self.xorReg(0, 0);
        self.xorReg(1, 1);
        self.emitCpuid();
        self.emit8(0x83); // cmp eax, 7
        self.emit8(0xF8);
        self.emit8(7);
        const fail0 = self.emitJcc32Fixed(0x2); // jb → done (scalar)

        // CPUID leaf 1: OSXSAVE (27) | AVX (28) in ECX.
        self.mov64imm(0, 1);
        self.xorReg(1, 1);
        self.emitCpuid();
        self.emit8(0x89); // mov eax, ecx
        self.emit8(0xC8);
        self.emit8(0x25); // and eax, 0x18000000
        self.emit32(0x18000000);
        self.emit8(0x3D); // cmp eax, 0x18000000
        self.emit32(0x18000000);
        const fail1 = self.emitJcc32Fixed(0x5); // jne → done

        // XGETBV(0): XMM | YMM | opmask | ZMM_Hi256 | Hi16_ZMM = 0xE6.
        self.xorReg(1, 1);
        self.emitXgetbv();
        self.emit8(0x25); // and eax, 0xE6
        self.emit32(0xE6);
        self.emit8(0x3D); // cmp eax, 0xE6
        self.emit32(0xE6);
        const fail2 = self.emitJcc32Fixed(0x5); // jne → done

        // CPUID leaf 7 subleaf 0: EBX bit 16 = AVX512F, EDX bit 11 = AVX512_VNNI.
        self.mov64imm(0, 7);
        self.xorReg(1, 1);
        self.emitCpuid();
        self.emit8(0xF7); // test ebx, 1<<16
        self.emit8(0xC3);
        self.emit32(1 << 16);
        const fail3 = self.emitJcc32Fixed(0x4); // jz → done
        self.emit8(0xF7); // test edx, 1<<11
        self.emit8(0xC2);
        self.emit32(1 << 11);
        const fail4 = self.emitJcc32Fixed(0x4); // jz → done

        // All present: AVX-512_VNNI (1).
        self.mov64imm(11, 1);

        const probe_done = self.code_len;
        add_patch(&patch_pos, &patch_to, &patch_n, fail0, probe_done);
        add_patch(&patch_pos, &patch_to, &patch_n, fail1, probe_done);
        add_patch(&patch_pos, &patch_to, &patch_n, fail2, probe_done);
        add_patch(&patch_pos, &patch_to, &patch_n, fail3, probe_done);
        add_patch(&patch_pos, &patch_to, &patch_n, fail4, probe_done);

        // Store the verdict and restore the argument registers.
        self.emitMemStoreDisp(10, 11, 0); // mov [r10], r11 (r10 still the slot)
        self.popReg(3);
        self.popReg(9);
        self.popReg(8);
        self.popReg(1);
        self.popReg(2);
        self.popReg(6);
        self.popReg(7);

        // Dispatch on the verdict.
        self.emit8(0x49); // cmp r11, 1
        self.emit8(0x83);
        self.emitModRM(3, 7, 11);
        self.emit8(1);
        const je_vnni_probed_pos = self.emitJcc32Fixed(0x4); // je → avx512 blob
        const jmp_scalar_probed_pos = self.emitJmp32Fixed();

        // ── the two blobs ───────────────────────────────────────────────
        const vnni_target = self.code_len;
        for (vnni_blob.vnni_dot_avx512_text) |b| self.emit8(b);
        const scalar_target = self.code_len;
        for (vnni_blob.vnni_dot_scalar_text) |b| self.emit8(b);

        // ── patch every relative jump ───────────────────────────────────
        for (0..patch_n) |i| self.patchRel32(patch_pos[i], patch_to[i]);
        self.patchRel32(je_vnni_cached_pos, vnni_target);
        self.patchRel32(jmp_scalar_cached_pos, scalar_target);
        self.patchRel32(je_vnni_probed_pos, vnni_target);
        self.patchRel32(jmp_scalar_probed_pos, scalar_target);
    }

    /// __lir_ce_head_f64 — the AVX2/scalar dispatcher for `@ce_head_f64`.
    /// Shares the cached CPU probe and the same two-blob split as @gemm_f64.
    fn emitCeHeadBlobRoutine(self: *IRCodegen) void {
        self.emitAvx2DispatchRoutine(ce_head_blob.ce_head_avx2_text, ce_head_blob.ce_head_scalar_text, &self.ce_head_f64_offset);
    }

    fn emitSwigluFwdBlobRoutine(self: *IRCodegen) void {
        self.emitAvx2DispatchRoutine(swiglu_blob.swiglu_fwd_avx2_text, swiglu_blob.swiglu_fwd_scalar_text, &self.swiglu_fwd_offset);
    }
    fn emitSwigluBwdBlobRoutine(self: *IRCodegen) void {
        self.emitAvx2DispatchRoutine(swiglu_blob.swiglu_bwd_avx2_text, swiglu_blob.swiglu_bwd_scalar_text, &self.swiglu_bwd_offset);
    }
    fn emitDwconv1dFwdBlobRoutine(self: *IRCodegen) void {
        self.emitAvx2DispatchRoutine(dwconv1d_blob.dwconv1d_fwd_avx2_text, dwconv1d_blob.dwconv1d_fwd_scalar_text, &self.dwconv1d_fwd_offset);
    }
    fn emitDwconv1dBwdBlobRoutine(self: *IRCodegen) void {
        self.emitAvx2DispatchRoutine(dwconv1d_blob.dwconv1d_bwd_avx2_text, dwconv1d_blob.dwconv1d_bwd_scalar_text, &self.dwconv1d_bwd_offset);
    }
    fn emitWinAttnFwdBlobRoutine(self: *IRCodegen) void {
        self.emitAvx2DispatchRoutine(win_attn_blob.win_attn_fwd_avx2_text, win_attn_blob.win_attn_fwd_scalar_text, &self.win_attn_fwd_offset);
    }
    fn emitWinAttnBwdBlobRoutine(self: *IRCodegen) void {
        self.emitAvx2DispatchRoutine(win_attn_blob.win_attn_bwd_avx2_text, win_attn_blob.win_attn_bwd_scalar_text, &self.win_attn_bwd_offset);
    }

    /// Emit a CPUID+XGETBV-probing dispatcher that tail-jumps into the AVX2
    /// blob or the SSE2-baseline blob. Both blobs must be position-independent
    /// with 0 `.text` relocations; the probe verdict is cached in
    /// `DATA_VADDR + GEMM_CPU_CACHE_SLOT`, shared by every kernel family since
    /// the four CPU features it tests are the same for all of them.
    fn emitAvx2DispatchRoutine(self: *IRCodegen, comptime avx2_blob: []const u8, comptime scalar_blob: []const u8, offset_out: *u32) void {
        offset_out.* = self.code_len;

        // Pending 32-bit displacements to patch after the blobs are laid out:
        // jz probe, je avx2 (cached), jmp scalar (cached), and the jz/jne
        // probe failures to probe_done.
        var patch_pos: [16]u32 = undefined;
        var patch_to: [16]u32 = undefined;
        var patch_n: usize = 0;
        const add_patch = struct {
            fn add(p: *[16]u32, t: *[16]u32, n: *usize, pos: u32, target: u32) void {
                p[n.*] = pos;
                t[n.*] = target;
                n.* += 1;
            }
        }.add;

        // ── fast path: cache hit? ───────────────────────────────────────
        self.mov64imm(10, DATA_VADDR + GEMM_CPU_CACHE_SLOT);
        self.emitMemLoadDisp(11, 10, 0); // r11 = cache slot
        self.emitRex(11, 11);
        self.emit8(0x85); // test r11, r11
        self.emitModRM(3, 11, 11);
        const jz_probe_pos = self.emitJcc32Fixed(0x4); // jz → probe
        self.emit8(0x49); // cmp r11, 1
        self.emit8(0x83);
        self.emitModRM(3, 7, 11);
        self.emit8(1);
        const je_avx2_cached_pos = self.emitJcc32Fixed(0x4); // je → avx2
        const jmp_scalar_cached_pos = self.emitJmp32Fixed();

        // ── cold path: probe once ───────────────────────────────────────
        const probe = self.code_len;
        add_patch(&patch_pos, &patch_to, &patch_n, jz_probe_pos, probe);

        self.pushReg(7); // rdi
        self.pushReg(6); // rsi
        self.pushReg(2); // rdx
        self.pushReg(1); // rcx
        self.pushReg(8); // r8
        self.pushReg(9); // r9
        self.pushReg(3); // rbx — cpuid clobbers it

        // Default verdict: scalar (2).
        self.mov64imm(11, 2);

        // CPUID leaf 0 -> EAX = i.  on the highest basic leaf. Leaf 7 does not
        // exist on anything older, and asking for it anyway returns the data
        // of the highest leaf the CPU knows - which can have bit 5 of EBX set
        // by coincidence and falsely enable AVX2.
        self.xorReg(0, 0);
        self.xorReg(1, 1);
        self.emitCpuid();
        self.emit8(0x83); // cmp eax, 7
        self.emit8(0xF8);
        self.emit8(7);
        const fail0 = self.emitJcc32Fixed(0x2); // jb -> done (scalar)

        // CPUID leaf 1: OSXSAVE (27) | AVX (28) in ECX.
        self.mov64imm(0, 1);
        self.xorReg(1, 1);
        self.emitCpuid();
        self.emit8(0x89); // mov eax, ecx
        self.emit8(0xC8);
        self.emit8(0x25); // and eax, 0x18000000
        self.emit32(0x18000000);
        self.emit8(0x3D); // cmp eax, 0x18000000
        self.emit32(0x18000000);
        const fail1 = self.emitJcc32Fixed(0x5); // jne → done

        // XGETBV(0) → XCR0 in EDX:EAX; need XMM | YMM = 0x6.
        self.xorReg(1, 1);
        self.emitXgetbv();
        self.emit8(0x25); // and eax, 6
        self.emit32(6);
        self.emit8(0x3D); // cmp eax, 6
        self.emit32(6);
        const fail2 = self.emitJcc32Fixed(0x5); // jne → done

        // FMA: leaf 1 ECX bit 12.
        self.mov64imm(0, 1);
        self.xorReg(1, 1);
        self.emitCpuid();
        self.emit8(0xF7); // test ecx, 0x1000
        self.emit8(0xC1);
        self.emit32(0x00001000);
        const fail3 = self.emitJcc32Fixed(0x4); // jz → done

        // AVX2: leaf 7 subleaf 0 EBX bit 5.
        self.mov64imm(0, 7);
        self.xorReg(1, 1);
        self.emitCpuid();
        self.emit8(0xF7); // test ebx, 0x20
        self.emit8(0xC3);
        self.emit32(0x00000020);
        const fail4 = self.emitJcc32Fixed(0x4); // jz → done

        // All four present: AVX2 (1).
        self.mov64imm(11, 1);

        const probe_done = self.code_len;
        add_patch(&patch_pos, &patch_to, &patch_n, fail0, probe_done);
        add_patch(&patch_pos, &patch_to, &patch_n, fail1, probe_done);
        add_patch(&patch_pos, &patch_to, &patch_n, fail2, probe_done);
        add_patch(&patch_pos, &patch_to, &patch_n, fail3, probe_done);
        add_patch(&patch_pos, &patch_to, &patch_n, fail4, probe_done);

        // Store the verdict and restore the argument registers.
        self.emitMemStoreDisp(10, 11, 0); // mov [r10], r11 (r10 still the slot)
        self.popReg(3);
        self.popReg(9);
        self.popReg(8);
        self.popReg(1);
        self.popReg(2);
        self.popReg(6);
        self.popReg(7);

        // Dispatch on the verdict.
        self.emit8(0x49); // cmp r11, 1
        self.emit8(0x83);
        self.emitModRM(3, 7, 11);
        self.emit8(1);
        const je_avx2_probed_pos = self.emitJcc32Fixed(0x4); // je → avx2
        const jmp_scalar_probed_pos = self.emitJmp32Fixed();

        // ── the two blobs ───────────────────────────────────────────────
        const avx2_target = self.code_len;
        for (avx2_blob) |b| self.emit8(b);
        const scalar_target = self.code_len;
        for (scalar_blob) |b| self.emit8(b);

        // ── patch every relative jump ───────────────────────────────────
        for (0..patch_n) |i| self.patchRel32(patch_pos[i], patch_to[i]);
        self.patchRel32(je_avx2_cached_pos, avx2_target);
        self.patchRel32(jmp_scalar_cached_pos, scalar_target);
        self.patchRel32(je_avx2_probed_pos, avx2_target);
        self.patchRel32(jmp_scalar_probed_pos, scalar_target);
    }

    /// Emit `0F 8x rel32` and return the position of the displacement field.
    /// Not registered in the reloc table: used only inside routines whose
    /// targets are patched by hand right after emission.
    fn emitJcc32Fixed(self: *IRCodegen, cc: u8) u32 {
        self.emit8(0x0F);
        self.emit8(0x80 | (cc & 0x0F));
        const pos = self.code_len;
        self.emit32(0);
        return pos;
    }

    /// Emit `E9 rel32` and return the position of the displacement field.
    fn emitJmp32Fixed(self: *IRCodegen) u32 {
        self.emit8(0xE9);
        const pos = self.code_len;
        self.emit32(0);
        return pos;
    }

    fn patchRel32(self: *IRCodegen, disp_pos: u32, target: u32) void {
        const disp: i32 = @intCast(@as(i64, @intCast(target)) - @as(i64, @intCast(disp_pos + 4)));
        std.mem.writeInt(i32, self.code[disp_pos..][0..4], disp, .little);
    }

    fn emitAssertFailRoutine(self: *IRCodegen) void {
        self.assert_fail_offset = self.code_len;
        const msg_idx = self.addString("Assertion failed\n");
        self.leaRipRodata(6, msg_idx);
        self.mov64imm(2, 17);
        self.mov64imm(7, 2);
        self.mov64imm(0, 1);
        self.syscallInst();
        self.mov64imm(7, 1);
        self.mov64imm(0, 60);
        self.syscallInst();
    }

    fn recordCfiTarget(self: *IRCodegen, target_fi: u32) void {
        for (0..self.cfi_target_count) |i| {
            if (self.cfi_targets[i] == target_fi) return;
        }
        if (self.cfi_target_count >= self.cfi_targets.len) {
            self.overflowed = true;
            return;
        }
        self.cfi_targets[self.cfi_target_count] = target_fi;
        self.cfi_target_count += 1;
    }

    fn reserveCfiTable(self: *IRCodegen) void {
        if (self.cfi_target_count == 0 or self.overflowed) return;
        const aligned: usize = (@as(usize, self.rodata_len) + 7) & ~@as(usize, 7);
        const bytes: usize = @as(usize, self.cfi_target_count) * 8;
        if (aligned + bytes > self.rodata.len) {
            self.overflowed = true;
            return;
        }
        while (self.rodata_len < aligned) {
            self.rodata[self.rodata_len] = 0;
            self.rodata_len += 1;
        }
        self.cfi_table_rodata_off = self.rodata_len;
        @memset(self.rodata[self.cfi_table_rodata_off..][0..bytes], 0);
        self.rodata_len += @intCast(bytes);
    }

    fn emitCfiRoutine(self: *IRCodegen) void {
        // __lir_chk_cfi(r11 = target_ptr): preserves r11; clobbers rax, rcx, rdx; traps if not an exact .fn_addr target
        self.chk_cfi_offset = self.code_len;
        if (self.cfi_target_count == 0) {
            self.emit8(0x0F);
            self.emit8(0x0B); // ud2
            return;
        }
        self.emit8(0x4D);
        self.emit8(0x85);
        self.emit8(0xDB); // test r11, r11
        const cfi_nonnull = self.emitJccReloc(0x5, .code_offset, 0, 0); // jnz
        self.emit8(0x0F);
        self.emit8(0x0B); // ud2
        self.relocs[cfi_nonnull].target_id = self.code_len;

        self.movRegReg(0, 11); // mov rax, r11
        self.leaRipCodeBase(1); // lea rcx, [rip -> code[0]]
        self.emit8(0x48);
        self.emit8(0x29);
        self.emit8(0xC8); // sub rax, rcx (offset from code[0])
        self.leaRipRodataOffset(1, self.cfi_table_rodata_off); // lea rcx, [rip -> cfi_table]
        self.mov64imm(2, self.cfi_target_count);
        const cfi_loop = self.code_len;
        self.emit8(0x48);
        self.emit8(0x3B);
        self.emit8(0x01); // cmp rax, [rcx]
        const cfi_hit = self.emitJccReloc(0x4, .code_offset, 0, 0); // je .ok
        self.emitAluRegImm32(0, 1, 8); // add rcx, 8
        self.emit8(0x48);
        self.emit8(0xFF);
        self.emit8(0xCA); // dec rdx
        _ = self.emitJccReloc(0x5, .code_offset, cfi_loop, 0); // jnz .loop
        self.emit8(0x0F);
        self.emit8(0x0B); // ud2
        self.relocs[cfi_hit].target_id = self.code_len;
        self.emit8(0xC3);
    }

    // ═══════════════════════════════════════════════════════════
    // Short-jump relaxation + relocation patching
    // ═══════════════════════════════════════════════════════════

    fn relocTargetCodeOffset(self: *const IRCodegen, r: Reloc) u32 {
        return switch (r.target_kind) {
            .code_offset => r.target_id,
            .block => self.block_offsets[r.fn_idx][r.target_id],
            .fn_call => self.fns[r.target_id].code_offset,
            .fn_tail => self.fns[r.target_id].param_store_offset,
            .printint => self.printint_offset,
            .malloc_fn => self.malloc_offset,
            .free_fn => self.free_offset,
            .chk_heap1_fn => self.chk_heap1_offset,
            .chk_heap4_fn => self.chk_heap4_offset,
            .chk_heap8_fn => self.chk_heap8_offset,
            .chk_ptr_n_fn => self.chk_ptr_n_offset,
            .chk_cfi_fn => self.chk_cfi_offset,
            .add_region_fn => self.add_region_offset,
            .register_region_fn => self.register_region_offset,
            .unregister_region_fn => self.unregister_region_offset,
            .gemm_f64_fn => self.gemm_f64_offset,
            .vnni_dot_fn => self.vnni_dot_offset,
            .ce_head_f64_fn => self.ce_head_f64_offset,
            .swiglu_fwd_fn => self.swiglu_fwd_offset,
            .swiglu_bwd_fn => self.swiglu_bwd_offset,
            .dwconv1d_fwd_fn => self.dwconv1d_fwd_offset,
            .dwconv1d_bwd_fn => self.dwconv1d_bwd_offset,
            .win_attn_fwd_fn => self.win_attn_fwd_offset,
            .win_attn_bwd_fn => self.win_attn_bwd_offset,
            .split_fn => self.split_offset,
            .array_new_fn => self.array_new_offset,
            .array_push_fn => self.array_push_offset,
            .array_get_fn => self.array_get_offset,
            .array_set_fn => self.array_set_offset,
            .float_to_str_fn => self.float_to_str_offset,
            .str_to_float_fn => self.str_to_float_offset,
            .sin_fn => self.sin_offset,
            .cos_fn => self.cos_offset,
            .sha256_fn => self.sha256_offset,
            .map_new_fn => self.map_new_offset,
            .map_set_fn => self.map_set_offset,
            .map_get_fn => self.map_get_offset,
            .map_has_fn => self.map_has_offset,
            .map_del_fn => self.map_del_offset,
            .chan_new_fn => self.chan_new_offset,
            .chan_send_fn => self.chan_send_offset,
            .chan_recv_fn => self.chan_recv_offset,
            .assert_fail_fn => self.assert_fail_offset,
            .text_start => self.text_user_start,
            .text_end => self.text_user_end,
            .rodata => ((self.code_len + 0xFFF) & ~@as(u32, 0xFFF)) + r.target_id,
        };
    }

    fn relaxAndPatch(self: *IRCodegen) void {
        if (self.invalid_reference or self.overflowed) return;
        const page_alloc = std.heap.page_allocator;
        const shrink_flags = page_alloc.alloc(bool, self.relocs.len) catch {
            self.overflowed = true;
            return;
        };
        defer page_alloc.free(shrink_flags);
        const shift_prefix = page_alloc.alloc(u32, self.relocs.len) catch {
            self.overflowed = true;
            return;
        };
        defer page_alloc.free(shift_prefix);
        const new_code = page_alloc.alloc(u8, MAX_CODE_BYTES) catch {
            self.overflowed = true;
            return;
        };
        defer page_alloc.free(new_code);

        var pass: u32 = 0;
        while (pass < 8) : (pass += 1) {
            var shrink_count: u32 = 0;
            @memset(shrink_flags[0..self.reloc_count], false);

            for (0..self.reloc_count) |ri| {
                const r = self.relocs[ri];
                if (r.relaxed) continue;
                if (r.kind != .jmp32 and r.kind != .jcc32) continue;
                const target = self.relocTargetCodeOffset(r);
                const disp: i64 = @as(i64, @intCast(target)) - @as(i64, @intCast(r.opcode_pos + 2));
                if (disp >= -128 and disp <= 127) {
                    shrink_flags[ri] = true;
                    shrink_count += 1;
                }
            }
            if (shrink_count == 0) break;

            var total_shift: u32 = 0;
            for (0..self.reloc_count) |ri| {
                shift_prefix[ri] = total_shift;
                if (shrink_flags[ri]) {
                    total_shift += @as(u32, self.relocs[ri].instr_len) - 2;
                }
            }

            const remap = struct {
                fn apply(relocs_in: []const Reloc, flags: []const bool, prefix: []const u32, count: u32, old_pos: u32) u32 {
                    var lo: usize = 0;
                    var hi: usize = count;
                    while (lo < hi) {
                        const mid = lo + (hi - lo) / 2;
                        if (relocs_in[mid].opcode_pos < old_pos) lo = mid + 1 else hi = mid;
                    }
                    if (lo == 0) return old_pos;
                    const idx = lo - 1;
                    const extra: u32 = if (flags[idx]) @as(u32, relocs_in[idx].instr_len) - 2 else 0;
                    return old_pos - (prefix[idx] + extra);
                }
            }.apply;

            var new_len: u32 = 0;
            var src_cursor: u32 = 0;
            for (0..self.reloc_count) |ri| {
                if (!shrink_flags[ri]) continue;
                const r = self.relocs[ri];
                const chunk = r.opcode_pos - src_cursor;
                @memcpy(new_code[new_len..][0..chunk], self.code[src_cursor..][0..chunk]);
                new_len += chunk;
                if (r.kind == .jmp32) {
                    new_code[new_len] = 0xEB;
                    new_code[new_len + 1] = 0;
                } else {
                    new_code[new_len] = 0x70 | (r.cc & 0x0F);
                    new_code[new_len + 1] = 0;
                }
                new_len += 2;
                src_cursor = r.opcode_pos + r.instr_len;
            }
            const tail = self.code_len - src_cursor;
            @memcpy(new_code[new_len..][0..tail], self.code[src_cursor..][0..tail]);
            new_len += tail;

            @memcpy(self.code[0..new_len], new_code[0..new_len]);
            self.code_len = new_len;

            for (0..self.fn_count) |fi_idx| {
                self.fns[fi_idx].code_offset = remap(self.relocs[0..self.reloc_count], shrink_flags[0..self.reloc_count], shift_prefix[0..self.reloc_count], self.reloc_count, self.fns[fi_idx].code_offset);
                self.fns[fi_idx].param_store_offset = remap(self.relocs[0..self.reloc_count], shrink_flags[0..self.reloc_count], shift_prefix[0..self.reloc_count], self.reloc_count, self.fns[fi_idx].param_store_offset);
                const ir_fn = &self.ir.fns[self.fns[fi_idx].ir_fn_idx];
                for (0..ir_fn.block_count) |bi| {
                    self.block_offsets[fi_idx][bi] = remap(self.relocs[0..self.reloc_count], shrink_flags[0..self.reloc_count], shift_prefix[0..self.reloc_count], self.reloc_count, self.block_offsets[fi_idx][bi]);
                }
            }
            self.printint_offset = remap(self.relocs[0..self.reloc_count], shrink_flags[0..self.reloc_count], shift_prefix[0..self.reloc_count], self.reloc_count, self.printint_offset);
            self.malloc_offset = remap(self.relocs[0..self.reloc_count], shrink_flags[0..self.reloc_count], shift_prefix[0..self.reloc_count], self.reloc_count, self.malloc_offset);
            self.free_offset = remap(self.relocs[0..self.reloc_count], shrink_flags[0..self.reloc_count], shift_prefix[0..self.reloc_count], self.reloc_count, self.free_offset);
            self.chk_heap1_offset = remap(self.relocs[0..self.reloc_count], shrink_flags[0..self.reloc_count], shift_prefix[0..self.reloc_count], self.reloc_count, self.chk_heap1_offset);
            self.chk_heap4_offset = remap(self.relocs[0..self.reloc_count], shrink_flags[0..self.reloc_count], shift_prefix[0..self.reloc_count], self.reloc_count, self.chk_heap4_offset);
            self.chk_heap8_offset = remap(self.relocs[0..self.reloc_count], shrink_flags[0..self.reloc_count], shift_prefix[0..self.reloc_count], self.reloc_count, self.chk_heap8_offset);
            self.chk_ptr_n_offset = remap(self.relocs[0..self.reloc_count], shrink_flags[0..self.reloc_count], shift_prefix[0..self.reloc_count], self.reloc_count, self.chk_ptr_n_offset);
            self.chk_cfi_offset = remap(self.relocs[0..self.reloc_count], shrink_flags[0..self.reloc_count], shift_prefix[0..self.reloc_count], self.reloc_count, self.chk_cfi_offset);
            self.add_region_offset = remap(self.relocs[0..self.reloc_count], shrink_flags[0..self.reloc_count], shift_prefix[0..self.reloc_count], self.reloc_count, self.add_region_offset);
            self.register_region_offset = remap(self.relocs[0..self.reloc_count], shrink_flags[0..self.reloc_count], shift_prefix[0..self.reloc_count], self.reloc_count, self.register_region_offset);
            self.unregister_region_offset = remap(self.relocs[0..self.reloc_count], shrink_flags[0..self.reloc_count], shift_prefix[0..self.reloc_count], self.reloc_count, self.unregister_region_offset);
            self.gemm_f64_offset = remap(self.relocs[0..self.reloc_count], shrink_flags[0..self.reloc_count], shift_prefix[0..self.reloc_count], self.reloc_count, self.gemm_f64_offset);
            self.vnni_dot_offset = remap(self.relocs[0..self.reloc_count], shrink_flags[0..self.reloc_count], shift_prefix[0..self.reloc_count], self.reloc_count, self.vnni_dot_offset);
            self.ce_head_f64_offset = remap(self.relocs[0..self.reloc_count], shrink_flags[0..self.reloc_count], shift_prefix[0..self.reloc_count], self.reloc_count, self.ce_head_f64_offset);
            self.swiglu_fwd_offset = remap(self.relocs[0..self.reloc_count], shrink_flags[0..self.reloc_count], shift_prefix[0..self.reloc_count], self.reloc_count, self.swiglu_fwd_offset);
            self.swiglu_bwd_offset = remap(self.relocs[0..self.reloc_count], shrink_flags[0..self.reloc_count], shift_prefix[0..self.reloc_count], self.reloc_count, self.swiglu_bwd_offset);
            self.dwconv1d_fwd_offset = remap(self.relocs[0..self.reloc_count], shrink_flags[0..self.reloc_count], shift_prefix[0..self.reloc_count], self.reloc_count, self.dwconv1d_fwd_offset);
            self.dwconv1d_bwd_offset = remap(self.relocs[0..self.reloc_count], shrink_flags[0..self.reloc_count], shift_prefix[0..self.reloc_count], self.reloc_count, self.dwconv1d_bwd_offset);
            self.win_attn_fwd_offset = remap(self.relocs[0..self.reloc_count], shrink_flags[0..self.reloc_count], shift_prefix[0..self.reloc_count], self.reloc_count, self.win_attn_fwd_offset);
            self.win_attn_bwd_offset = remap(self.relocs[0..self.reloc_count], shrink_flags[0..self.reloc_count], shift_prefix[0..self.reloc_count], self.reloc_count, self.win_attn_bwd_offset);
            self.split_offset = remap(self.relocs[0..self.reloc_count], shrink_flags[0..self.reloc_count], shift_prefix[0..self.reloc_count], self.reloc_count, self.split_offset);
            self.array_new_offset = remap(self.relocs[0..self.reloc_count], shrink_flags[0..self.reloc_count], shift_prefix[0..self.reloc_count], self.reloc_count, self.array_new_offset);
            self.array_push_offset = remap(self.relocs[0..self.reloc_count], shrink_flags[0..self.reloc_count], shift_prefix[0..self.reloc_count], self.reloc_count, self.array_push_offset);
            self.array_get_offset = remap(self.relocs[0..self.reloc_count], shrink_flags[0..self.reloc_count], shift_prefix[0..self.reloc_count], self.reloc_count, self.array_get_offset);
            self.array_set_offset = remap(self.relocs[0..self.reloc_count], shrink_flags[0..self.reloc_count], shift_prefix[0..self.reloc_count], self.reloc_count, self.array_set_offset);
            self.float_to_str_offset = remap(self.relocs[0..self.reloc_count], shrink_flags[0..self.reloc_count], shift_prefix[0..self.reloc_count], self.reloc_count, self.float_to_str_offset);
            self.str_to_float_offset = remap(self.relocs[0..self.reloc_count], shrink_flags[0..self.reloc_count], shift_prefix[0..self.reloc_count], self.reloc_count, self.str_to_float_offset);
            self.sin_offset = remap(self.relocs[0..self.reloc_count], shrink_flags[0..self.reloc_count], shift_prefix[0..self.reloc_count], self.reloc_count, self.sin_offset);
            self.cos_offset = remap(self.relocs[0..self.reloc_count], shrink_flags[0..self.reloc_count], shift_prefix[0..self.reloc_count], self.reloc_count, self.cos_offset);
            self.sha256_offset = remap(self.relocs[0..self.reloc_count], shrink_flags[0..self.reloc_count], shift_prefix[0..self.reloc_count], self.reloc_count, self.sha256_offset);
            self.map_new_offset = remap(self.relocs[0..self.reloc_count], shrink_flags[0..self.reloc_count], shift_prefix[0..self.reloc_count], self.reloc_count, self.map_new_offset);
            self.map_set_offset = remap(self.relocs[0..self.reloc_count], shrink_flags[0..self.reloc_count], shift_prefix[0..self.reloc_count], self.reloc_count, self.map_set_offset);
            self.map_get_offset = remap(self.relocs[0..self.reloc_count], shrink_flags[0..self.reloc_count], shift_prefix[0..self.reloc_count], self.reloc_count, self.map_get_offset);
            self.map_has_offset = remap(self.relocs[0..self.reloc_count], shrink_flags[0..self.reloc_count], shift_prefix[0..self.reloc_count], self.reloc_count, self.map_has_offset);
            self.map_del_offset = remap(self.relocs[0..self.reloc_count], shrink_flags[0..self.reloc_count], shift_prefix[0..self.reloc_count], self.reloc_count, self.map_del_offset);
            self.chan_new_offset = remap(self.relocs[0..self.reloc_count], shrink_flags[0..self.reloc_count], shift_prefix[0..self.reloc_count], self.reloc_count, self.chan_new_offset);
            self.chan_send_offset = remap(self.relocs[0..self.reloc_count], shrink_flags[0..self.reloc_count], shift_prefix[0..self.reloc_count], self.reloc_count, self.chan_send_offset);
            self.chan_recv_offset = remap(self.relocs[0..self.reloc_count], shrink_flags[0..self.reloc_count], shift_prefix[0..self.reloc_count], self.reloc_count, self.chan_recv_offset);
            self.assert_fail_offset = remap(self.relocs[0..self.reloc_count], shrink_flags[0..self.reloc_count], shift_prefix[0..self.reloc_count], self.reloc_count, self.assert_fail_offset);
            self.text_user_start = remap(self.relocs[0..self.reloc_count], shrink_flags[0..self.reloc_count], shift_prefix[0..self.reloc_count], self.reloc_count, self.text_user_start);
            self.text_user_end = remap(self.relocs[0..self.reloc_count], shrink_flags[0..self.reloc_count], shift_prefix[0..self.reloc_count], self.reloc_count, self.text_user_end);

            for (0..self.reloc_count) |ri| {
                if (self.relocs[ri].target_kind == .code_offset) {
                    self.relocs[ri].target_id = remap(self.relocs[0..self.reloc_count], shrink_flags[0..self.reloc_count], shift_prefix[0..self.reloc_count], self.reloc_count, self.relocs[ri].target_id);
                }
            }
            for (0..self.reloc_count) |ri| {
                self.relocs[ri].opcode_pos -= shift_prefix[ri];
                if (shrink_flags[ri]) {
                    self.relocs[ri].instr_len = 2;
                    self.relocs[ri].relaxed = true;
                }
            }
        }

        // Populate exact relaxed function entry offsets into read-only CFI table
        for (0..self.cfi_target_count) |ci| {
            const tfi = self.cfi_targets[ci];
            const off: u64 = self.fns[tfi].code_offset;
            std.mem.writeInt(u64, self.rodata[self.cfi_table_rodata_off + ci * 8 ..][0..8], off, .little);
        }

        for (0..self.reloc_count) |ri| {
            const r = self.relocs[ri];
            const target = self.relocTargetCodeOffset(r);
            if (r.relaxed) {
                const disp: i8 = @intCast(@as(i64, @intCast(target)) - @as(i64, @intCast(r.opcode_pos + 2)));
                self.code[r.opcode_pos + 1] = @bitCast(disp);
            } else {
                switch (r.kind) {
                    .jmp32, .call32 => {
                        const disp: i32 = @intCast(@as(i64, @intCast(target)) - @as(i64, @intCast(r.opcode_pos + 5)));
                        std.mem.writeInt(i32, self.code[r.opcode_pos + 1 ..][0..4], disp, .little);
                    },
                    .jcc32 => {
                        const disp: i32 = @intCast(@as(i64, @intCast(target)) - @as(i64, @intCast(r.opcode_pos + 6)));
                        std.mem.writeInt(i32, self.code[r.opcode_pos + 2 ..][0..4], disp, .little);
                    },
                    .rip_code, .rip_rodata => {
                        const disp: i32 = @intCast(@as(i64, @intCast(target)) - @as(i64, @intCast(r.opcode_pos + 7)));
                        std.mem.writeInt(i32, self.code[r.opcode_pos + 3 ..][0..4], disp, .little);
                    },
                }
            }
        }
    }

    fn findFn(self: *const IRCodegen, name: []const u8) ?u32 {
        for (0..self.fn_count) |i| {
            if (eql(self.irFnName(@intCast(i)), name)) return @intCast(i);
        }
        return null;
    }

    // ═══════════════════════════════════════════════════════════
    // ELF64 output emission (Strict W^X: RX .text, R-only NX .rodata, RW NX .bss, NX stack)
    // ═══════════════════════════════════════════════════════════

    pub fn requiredOutputSize(self: *const IRCodegen) usize {
        const header_size: usize = 64;
        const phdr_size: usize = 56;
        const num_phdrs: usize = if (self.rodata_len > 0) 4 else 3;
        const raw_offset = header_size + phdr_size * num_phdrs;
        const code_file_offset = (raw_offset + 0xFFF) & ~@as(usize, 0xFFF);
        if (self.rodata_len == 0) {
            return code_file_offset + @as(usize, self.code_len);
        }
        const rodata_file_offset = (code_file_offset + @as(usize, self.code_len) + 0xFFF) & ~@as(usize, 0xFFF);
        return rodata_file_offset + @as(usize, self.rodata_len);
    }

    pub fn generateELF(self: *IRCodegen, output: []u8) usize {
        if (output.len < self.requiredOutputSize()) return 0;

        var pos: usize = 0;
        const header_size: u64 = 64;
        const phdr_size: u64 = 56;
        const has_rodata = self.rodata_len > 0;
        const num_phdrs: u64 = if (has_rodata) 4 else 3;
        const raw_offset = header_size + phdr_size * num_phdrs;
        const code_file_offset = (raw_offset + 0xFFF) & ~@as(u64, 0xFFF);
        const rodata_file_offset = (code_file_offset + @as(u64, self.code_len) + 0xFFF) & ~@as(u64, 0xFFF);
        const code_vaddr: u64 = 0x400000;
        const entry = code_vaddr + code_file_offset;

        output[0..16].* = .{ 0x7F, 'E', 'L', 'F', 2, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0 };
        write16(output[16..], 2);
        write16(output[18..], 62);
        write32(output[20..], 1);
        write64(output[24..], entry);
        write64(output[32..], header_size);
        write64(output[40..], 0);
        write32(output[48..], 0);
        write16(output[52..], 64);
        write16(output[54..], 56);
        write16(output[56..], @intCast(num_phdrs));
        write16(output[58..], 64);
        write16(output[60..], 0);
        write16(output[62..], 0);
        pos = 64;

        // PHDR 0: PT_LOAD (PF_R | PF_X) — headers + executable .text only
        write32(output[pos..][0..4], 1);
        pos += 4;
        write32(output[pos..][0..4], 5);
        pos += 4;
        write64(output[pos..][0..8], 0);
        pos += 8;
        write64(output[pos..][0..8], code_vaddr);
        pos += 8;
        write64(output[pos..][0..8], code_vaddr);
        pos += 8;
        write64(output[pos..][0..8], code_file_offset + @as(u64, self.code_len));
        pos += 8;
        write64(output[pos..][0..8], code_file_offset + @as(u64, self.code_len));
        pos += 8;
        write64(output[pos..][0..8], 0x1000);
        pos += 8;

        // PHDR 1 (if rodata present): PT_LOAD (PF_R ONLY) — Non-Executable, Read-Only .rodata
        if (has_rodata) {
            const rodata_vaddr = code_vaddr + rodata_file_offset;
            write32(output[pos..][0..4], 1);
            pos += 4;
            write32(output[pos..][0..4], 4);
            pos += 4; // PF_R only (no W, no X)
            write64(output[pos..][0..8], rodata_file_offset);
            pos += 8;
            write64(output[pos..][0..8], rodata_vaddr);
            pos += 8;
            write64(output[pos..][0..8], rodata_vaddr);
            pos += 8;
            write64(output[pos..][0..8], @as(u64, self.rodata_len));
            pos += 8;
            write64(output[pos..][0..8], @as(u64, self.rodata_len));
            pos += 8;
            write64(output[pos..][0..8], 0x1000);
            pos += 8;
        }

        // PT_LOAD (PF_R | PF_W) 64 KiB BSS/data page at DATA_VADDR (Non-Executable)
        write32(output[pos..][0..4], 1);
        pos += 4;
        write32(output[pos..][0..4], 6);
        pos += 4;
        write64(output[pos..][0..8], 0);
        pos += 8;
        write64(output[pos..][0..8], DATA_VADDR);
        pos += 8;
        write64(output[pos..][0..8], DATA_VADDR);
        pos += 8;
        write64(output[pos..][0..8], 0);
        pos += 8;
        write64(output[pos..][0..8], 0x10000);
        pos += 8;
        write64(output[pos..][0..8], 0x10000);
        pos += 8;

        // PT_GNU_STACK (PF_R | PF_W) — Non-Executable Stack
        write32(output[pos..][0..4], 0x6474e551);
        pos += 4;
        write32(output[pos..][0..4], 6);
        pos += 4;
        write64(output[pos..][0..8], 0);
        pos += 8;
        write64(output[pos..][0..8], 0);
        pos += 8;
        write64(output[pos..][0..8], 0);
        pos += 8;
        write64(output[pos..][0..8], 0);
        pos += 8;
        write64(output[pos..][0..8], 0);
        pos += 8;
        write64(output[pos..][0..8], 0x10);
        pos += 8;

        while (pos < code_file_offset) {
            output[pos] = 0;
            pos += 1;
        }

        @memcpy(output[pos..][0..self.code_len], self.code[0..self.code_len]);
        pos += self.code_len;
        if (has_rodata) {
            while (pos < rodata_file_offset) {
                output[pos] = 0;
                pos += 1;
            }
            @memcpy(output[pos..][0..self.rodata_len], self.rodata[0..self.rodata_len]);
            pos += self.rodata_len;
        }

        return pos;
    }
};

var cg_us: [8]u64 = @splat(0);
var cg_on: bool = false;
fn cgInit() void {
    if (cg_on) return;
    cg_on = util.getEnv("LIR_CG") != null;
}
fn cgAdd(slot: usize, t0: i64) void {
    if (slot < 8) cg_us[slot] += @intCast(@max(0, std.Io.Clock.now(util.io(), .monotonic).toMicroseconds() - t0));
}
pub fn cgAddPub(slot: usize, t0: i64) void {
    cgAdd(slot, t0);
}
pub fn cgDump() void {
    if (!cg_on) return;
    std.debug.print("---- codegen (us): regalloc={d} emit={d} runtime_routines={d} elf={d}\n", .{ cg_us[0], cg_us[1], cg_us[2], cg_us[3] });
}
