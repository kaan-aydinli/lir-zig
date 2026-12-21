// KINETA GPU training host for the Intel Arc (OpenCL) path.
//
// Build:
//   zig build-exe kineta/gpu/kineta_gpu_host.zig -lc -lOpenCL -O ReleaseFast -femit-bin=/tmp/kineta_gpu_host
// Run (after `lir build kineta/src/gpu_train.lir --emit-cl -o gpu_train.cl`):
//   kineta_gpu_host <bundle.bin> <gpu_train.cl> [--steps N] [--batch B] [--check] [--nocheck] [--save out.bin]
//
// The bundle comes from `kineta/src/gpu_export.lir -- gpu-export <corpus> <out.bin> [steps] [batch] [seed]`.
// No OpenCL headers are required: the small OpenCL 1.2 C API surface used here
// is declared directly and linked against the system libOpenCL.

const std = @import("std");

const P = ?*anyopaque;
const cl_int = i32;
const cl_uint = u32;
const cl_ulong = u64;

const CL_DEVICE_TYPE_GPU: u64 = 4;
const CL_MEM_READ_WRITE: u64 = 1;
const CL_MEM_COPY_HOST_PTR: u64 = 32;
const CL_QUEUE_PROFILING_ENABLE: u64 = 2;
const CL_PROGRAM_BUILD_LOG: u32 = 0x1183;
const CL_DEVICE_NAME: u32 = 0x102B;
const CL_PROFILING_COMMAND_START: u32 = 0x1282;
const CL_PROFILING_COMMAND_END: u32 = 0x1283;

extern "c" fn clGetPlatformIDs(num: u32, platforms: [*]P, n: ?*u32) cl_int;
extern "c" fn clGetDeviceIDs(platform: P, dtype: u64, num: u32, devices: [*]P, n: ?*u32) cl_int;
extern "c" fn clGetDeviceInfo(dev: P, param: u32, size: usize, val: ?*anyopaque, ret: ?*usize) cl_int;
extern "c" fn clCreateContext(props: ?[*]const isize, ndev: u32, devs: *const P, notify: ?*const anyopaque, ud: ?*anyopaque, err: ?*cl_int) P;
extern "c" fn clCreateCommandQueue(ctx: P, dev: P, props: u64, err: ?*cl_int) P;
extern "c" fn clCreateProgramWithSource(ctx: P, count: u32, strs: [*]const [*:0]const u8, lens: ?[*]const usize, err: ?*cl_int) P;
extern "c" fn clBuildProgram(prog: P, ndev: u32, devs: ?*const P, opts: ?[*:0]const u8, notify: ?*const anyopaque, ud: ?*anyopaque) cl_int;
extern "c" fn clGetProgramBuildInfo(prog: P, dev: P, param: u32, size: usize, val: ?*anyopaque, ret: ?*usize) cl_int;
extern "c" fn clCreateKernel(prog: P, name: [*:0]const u8, err: ?*cl_int) P;
extern "c" fn clCreateBuffer(ctx: P, flags: u64, size: usize, host: ?*const anyopaque, err: ?*cl_int) P;
extern "c" fn clSetKernelArg(k: P, idx: u32, size: usize, val: *const anyopaque) cl_int;
extern "c" fn clEnqueueNDRangeKernel(q: P, k: P, dim: u32, off: ?[*]const usize, gws: [*]const usize, lws: ?[*]const usize, ne: u32, evs: ?[*]const P, ev: ?*P) cl_int;
extern "c" fn clEnqueueReadBuffer(q: P, m: P, blocking: u32, off: usize, size: usize, dst: *anyopaque, ne: u32, evs: ?[*]const P, ev: ?*P) cl_int;
extern "c" fn clEnqueueWriteBuffer(q: P, m: P, blocking: u32, off: usize, size: usize, src: *const anyopaque, ne: u32, evs: ?[*]const P, ev: ?*P) cl_int;
extern "c" fn clFinish(q: P) cl_int;
extern "c" fn clWaitForEvents(ne: u32, evs: *const P) cl_int;
extern "c" fn clGetEventProfilingInfo(ev: P, param: u32, size: usize, val: *anyopaque, ret: ?*usize) cl_int;
extern "c" fn clReleaseEvent(ev: P) cl_int;

const GV: i64 = 300;
const GD: i64 = 16;
const GL: i64 = 4;
const GE: i64 = 4;
const GN_PARAMS: usize = 10944;
const GW_N: usize = 75376; // weights + 2 x 8192 x 4 f64 RoPE tables
const G_ITEM_STRIDE: usize = 15168;
const G_OS_BYTES: usize = 199736 + 171 * 2 * 8;
const G_OS_RNG: usize = 24624;
const G_GROUPS: usize = 171;
const G_L: usize = 16; // work-items per sequence in the kg_seq_grad work-group

fn rd64(b: []const u8, off: usize) u64 {
    return std.mem.readInt(u64, b[off..][0..8], .little);
}

fn rdF64(b: []const u8, off: usize) f64 {
    return @bitCast(rd64(b, off));
}

fn f64bits(v: f64) u64 {
    return @bitCast(v);
}

fn ck(rc: cl_int, what: []const u8) !void {
    if (rc != 0) {
        std.debug.print("OpenCL error {d} at {s}\n", .{ rc, what });
        return error.OpenCl;
    }
}

fn setPtr(k: P, idx: u32, mem: P) !void {
    var v: P = mem;
    try ck(clSetKernelArg(k, idx, @sizeOf(P), @ptrCast(&v)), "clSetKernelArg(mem)");
}

fn setU64(k: P, idx: u32, v: u64) !void {
    var x = v;
    try ck(clSetKernelArg(k, idx, 8, @ptrCast(&x)), "clSetKernelArg(u64)");
}

fn nowNs(io: std.Io) i128 {
    return std.Io.Clock.now(.awake, io).nanoseconds;
}

pub fn main(init: std.process.Init.Minimal) !void {
    var threaded: std.Io.Threaded = .init(std.heap.page_allocator, .{});
    const io = threaded.io();
    const alloc = std.heap.page_allocator;
    const args = try init.args.toSlice(alloc);
    if (args.len < 3) {
        std.debug.print("usage: kineta_gpu_host <bundle.bin> <gpu_train.cl> [--steps N] [--batch B] [--check] [--nocheck] [--save out.bin]\n", .{});
        return;
    }
    const bundle_path: []const u8 = args[1];
    const cl_path: []const u8 = args[2];
    var opt_steps: i64 = -1;
    var opt_batch: i64 = -1;
    var check_only = false;
    var no_check = false;
    var save_path: ?[]const u8 = null;
    var i: usize = 3;
    while (i < args.len) : (i += 1) {
        if (std.mem.eql(u8, args[i], "--steps") and i + 1 < args.len) {
            i += 1;
            opt_steps = try std.fmt.parseInt(i64, args[i], 10);
        } else if (std.mem.eql(u8, args[i], "--batch") and i + 1 < args.len) {
            i += 1;
            opt_batch = try std.fmt.parseInt(i64, args[i], 10);
        } else if (std.mem.eql(u8, args[i], "--save") and i + 1 < args.len) {
            i += 1;
            save_path = args[i];
        } else if (std.mem.eql(u8, args[i], "--check")) {
            check_only = true;
        } else if (std.mem.eql(u8, args[i], "--nocheck")) {
            no_check = true;
        }
    }

    const bundle = try std.Io.Dir.cwd().readFileAlloc(io, bundle_path, alloc, .limited(1 << 29));
    if (bundle.len < 64 or !std.mem.eql(u8, bundle[0..6], "KGPUv1")) {
        std.debug.print("bad bundle magic\n", .{});
        return error.BadBundle;
    }
    var off: usize = 8;
    const seed: i64 = @bitCast(rd64(bundle, off));
    off += 8;
    const total_toks: usize = @intCast(rd64(bundle, off));
    off += 8;
    const batch_b: i64 = @intCast(rd64(bundle, off));
    off += 8;
    const steps_b: i64 = @intCast(rd64(bundle, off));
    off += 8;
    const ref_slen: i64 = @intCast(rd64(bundle, off));
    off += 8;
    const lens_off = off;
    off += 8 * @as(usize, @intCast(steps_b));
    const toks_off = off;
    off += 8 * total_toks;
    off += 8 * 128; // held-out tail
    const w_off = off;
    off += 8 * GW_N;
    const p_off = off;
    off += 8 * GN_PARAMS;
    off += 8 * @as(usize, @intCast(ref_slen));
    const ref_grad_off = off;
    off += 8 * GN_PARAMS;
    const ref_loss = rdF64(bundle, off);

    const steps: i64 = if (opt_steps > 0 and opt_steps < steps_b) opt_steps else steps_b;
    const batch: i64 = if (opt_batch > 0 and opt_batch <= batch_b) opt_batch else batch_b;
    var warm = @divTrunc(steps, 10);
    if (warm < 1) warm = 1;
    if (warm > 50) warm = 50;
    var decay_start = @divTrunc(steps * 3, 4);
    if (decay_start <= warm) decay_start = warm + 1;
    if (decay_start >= steps) decay_start = steps - 1;
    const lr_max: f64 = 0.000003;
    const lr_min: f64 = lr_max * 0.1;
    const wd: f64 = 0.0;

    // ---- OpenCL setup ----
    var plat: [4]P = undefined;
    var np: u32 = 0;
    try ck(clGetPlatformIDs(4, plat[0..].ptr, &np), "clGetPlatformIDs");
    if (np == 0) return error.NoPlatform;
    var devs: [4]P = undefined;
    var nd: u32 = 0;
    try ck(clGetDeviceIDs(plat[0], CL_DEVICE_TYPE_GPU, 4, devs[0..].ptr, &nd), "clGetDeviceIDs");
    if (nd == 0) return error.NoGpu;
    var namebuf: [128]u8 = undefined;
    _ = clGetDeviceInfo(devs[0], CL_DEVICE_NAME, 127, &namebuf, null);
    std.debug.print("gpu_device: {s}\n", .{std.mem.sliceTo(&namebuf, 0)});

    var err: cl_int = 0;
    const ctx = clCreateContext(null, 1, &devs[0], null, null, &err);
    try ck(err, "clCreateContext");
    const q = clCreateCommandQueue(ctx, devs[0], CL_QUEUE_PROFILING_ENABLE, &err);
    try ck(err, "clCreateCommandQueue");
    const raw_src = try std.Io.Dir.cwd().readFileAlloc(io, cl_path, alloc, .limited(1 << 27));
    const src: [*:0]const u8 = (raw_src.ptr)[0..raw_src.len :0];
    var srcs: [1][*:0]const u8 = .{src};
    var lens: [1]usize = .{raw_src.len};
    const prog = clCreateProgramWithSource(ctx, 1, srcs[0..].ptr, lens[0..].ptr, &err);
    try ck(err, "clCreateProgramWithSource");
    const brc = clBuildProgram(prog, 1, &devs[0], null, null, null);
    if (brc != 0) {
        var lb: [16384]u8 = undefined;
        var ls: usize = 0;
        _ = clGetProgramBuildInfo(prog, devs[0], CL_PROGRAM_BUILD_LOG, lb.len, &lb, &ls);
        std.debug.print("build log:\n{s}\n", .{lb[0..ls]});
        return error.BuildFailed;
    }
    err = 0;
    const k_grad = clCreateKernel(prog, "kg_seq_grad", &err);
    try ck(err, "clCreateKernel(kg_seq_grad)");
    err = 0;
    const k_apply = clCreateKernel(prog, "kg_apply_step", &err);
    try ck(err, "clCreateKernel(kg_apply_step)");
    err = 0;
    const k_reduce = clCreateKernel(prog, "kg_reduce_grad", &err);
    try ck(err, "clCreateKernel(kg_reduce_grad)");
    err = 0;
    const k_bias = clCreateKernel(prog, "kg_update_bias", &err);
    try ck(err, "clCreateKernel(kg_update_bias)");

    // ---- device buffers ----
    err = 0;
    const mem_p = clCreateBuffer(ctx, CL_MEM_READ_WRITE | CL_MEM_COPY_HOST_PTR, GN_PARAMS * 8, bundle[p_off..].ptr, &err);
    try ck(err, "buffer p");
    err = 0;
    const mem_w = clCreateBuffer(ctx, CL_MEM_READ_WRITE | CL_MEM_COPY_HOST_PTR, GW_N * 8, bundle[w_off..].ptr, &err);
    try ck(err, "buffer w");
    const st_items: usize = @intCast(batch);
    err = 0;
    const mem_st = clCreateBuffer(ctx, CL_MEM_READ_WRITE, st_items * G_ITEM_STRIDE * 8, null, &err);
    try ck(err, "buffer st");
    // Size the upload buffer from the bundle's longest step instead of a
    // short-context cap, so 4K/8K bundles work without over-allocating.
    var max_sl: i64 = 1;
    var len_i: usize = 0;
    while (len_i < @as(usize, @intCast(steps_b))) : (len_i += 1) {
        const sl_i: i64 = @intCast(rd64(bundle, lens_off + len_i * 8));
        if (sl_i > max_sl) max_sl = sl_i;
    }
    const max_step_toks: usize = @intCast(batch_b * max_sl);
    err = 0;
    const mem_toks = clCreateBuffer(ctx, CL_MEM_READ_WRITE, max_step_toks * 8, null, &err);
    try ck(err, "buffer toks");
    err = 0;
    const mem_loss = clCreateBuffer(ctx, CL_MEM_READ_WRITE, st_items * 8, null, &err);
    try ck(err, "buffer losses");
    const os_host = try alloc.alloc(u8, G_OS_BYTES);
    @memset(os_host, 0);
    std.mem.writeInt(i64, os_host[G_OS_RNG..][0..8], seed, .little);
    err = 0;
    const mem_os = clCreateBuffer(ctx, CL_MEM_READ_WRITE | CL_MEM_COPY_HOST_PTR, G_OS_BYTES, os_host.ptr, &err);
    try ck(err, "buffer os");
    err = 0;
    const mem_meta = clCreateBuffer(ctx, CL_MEM_READ_WRITE, 9 * 8, null, &err);
    try ck(err, "buffer meta");
    err = 0;
    const mem_grad = clCreateBuffer(ctx, CL_MEM_READ_WRITE, GN_PARAMS * 8, null, &err);
    try ck(err, "buffer grad");

    // Step 0 token offset.
    const step0_slen: i64 = @intCast(rd64(bundle, lens_off));
    var losses_host: []f64 = &.{};
    // One 16-lane work-group per sequence; the group splits the per-token
    // row/column/head work over its lanes.
    const gws_items: [1]usize = .{st_items * G_L};
    const lws_items: [1]usize = .{G_L};
    // Kernel arguments that never change across steps.
    try setPtr(k_grad, 0, mem_p);
    try setPtr(k_grad, 1, mem_w);
    try setPtr(k_grad, 2, mem_st);
    try setPtr(k_grad, 3, mem_toks);
    try setPtr(k_grad, 4, mem_loss);
    try setU64(k_grad, 5, @intCast(batch));
    try setU64(k_grad, 6, @intCast(step0_slen));
    // ---- gradient check against the CPU reference (first sequence) ----
    if (!no_check) {
        try ck(clEnqueueWriteBuffer(q, mem_toks, 1, 0, @as(usize, @intCast(batch * step0_slen)) * 8, bundle[toks_off..].ptr, 0, null, null), "upload toks(check)");
        try ck(clEnqueueNDRangeKernel(q, k_grad, 1, null, gws_items[0..].ptr, lws_items[0..].ptr, 0, null, null), "launch kg_seq_grad(check)");
        try ck(clFinish(q), "clFinish(check)");
        losses_host = try alloc.alloc(f64, st_items);
        try ck(clEnqueueReadBuffer(q, mem_loss, 1, 0, st_items * 8, losses_host.ptr, 0, null, null), "read losses(check)");
        const gpu_item0 = try alloc.alloc(f64, GN_PARAMS);
        try ck(clEnqueueReadBuffer(q, mem_st, 1, 4208 * 8, GN_PARAMS * 8, gpu_item0.ptr, 0, null, null), "read grad(item0)");
        var sum_sq_err: f64 = 0.0;
        var sum_sq_ref: f64 = 0.0;
        var max_abs: f64 = 0.0;
        var gi: usize = 0;
        while (gi < GN_PARAMS) : (gi += 1) {
            const ref = rdF64(bundle, ref_grad_off + gi * 8);
            const d = gpu_item0[gi] - ref;
            sum_sq_err += d * d;
            sum_sq_ref += ref * ref;
            if (@abs(d) > max_abs) max_abs = @abs(d);
        }
        const rel_err = @sqrt(sum_sq_err / (sum_sq_ref + 1e-300));
        std.debug.print("check: gpu_item0_loss={e:.6} cpu_ref_loss={e:.6} grad_rel_l2_err={e:.3} grad_max_abs_err={e:.3}\n", .{ losses_host[0], ref_loss, rel_err, max_abs });
        if (check_only) return;
    }

    // ---- training ----
    if (losses_host.len == 0) losses_host = try alloc.alloc(f64, st_items);
    // One meta block per step: the enqueue below is non-blocking, so the
    // source memory must stay valid until the queued write executes. A single
    // reused stack array races with the queue and makes runs non-deterministic.
    const steps_u: usize = @intCast(steps);
    const meta_all = try alloc.alloc(u64, steps_u * 9);
    var meta: [9]u64 = undefined;
    meta[0] = @intCast(batch);
    meta[3] = @intCast(steps);
    meta[4] = @intCast(warm);
    meta[5] = @intCast(decay_start);
    meta[6] = f64bits(lr_max);
    meta[7] = f64bits(lr_min);
    meta[8] = f64bits(wd);

    var toks_cur: usize = 0;
    const prof_n: usize = @min(@as(usize, @intCast(steps)), 5);
    var ev_grad: [5]P = .{ null, null, null, null, null };
    var ev_reduce: [5]P = .{ null, null, null, null, null };
    var ev_apply: [5]P = .{ null, null, null, null, null };
    var ev_bias: [5]P = .{ null, null, null, null, null };
    var total_tokens: u64 = 0;
    var first_loss: f64 = 0.0;
    var last_loss: f64 = 0.0;
    var best_loss: f64 = 1e300;
    const t0 = nowNs(io);
    var s: i64 = 0;
    while (s < steps) : (s += 1) {
        const sl: i64 = @intCast(rd64(bundle, lens_off + @as(usize, @intCast(s)) * 8));
        const n_tok_step: usize = @intCast(batch * sl);
        const src_off = toks_off + toks_cur * 8;
        try ck(clEnqueueWriteBuffer(q, mem_toks, 0, 0, n_tok_step * 8, bundle[src_off..].ptr, 0, null, null), "upload toks");
        toks_cur += @intCast(batch_b * sl);
        meta[1] = @intCast(sl);
        meta[2] = @intCast(s);
        const mslot = meta_all[@as(usize, @intCast(s)) * 9 ..][0..9];
        @memcpy(mslot, &meta);
        try ck(clEnqueueWriteBuffer(q, mem_meta, 0, 0, 9 * 8, mslot.ptr, 0, null, null), "upload meta");
        try setU64(k_grad, 5, @intCast(batch));
        try setU64(k_grad, 6, @intCast(sl));
        try setPtr(k_reduce, 0, mem_st);
        try setPtr(k_reduce, 1, mem_grad);
        try setU64(k_reduce, 2, @intCast(batch));
        try setU64(k_reduce, 3, @intCast(sl));
        try setPtr(k_apply, 0, mem_p);
        try setPtr(k_apply, 1, mem_grad);
        try setPtr(k_apply, 2, mem_w);
        try setPtr(k_apply, 3, mem_os);
        try setPtr(k_apply, 4, mem_meta);
        try setPtr(k_bias, 0, mem_w);
        try setPtr(k_bias, 1, mem_st);
        try setU64(k_bias, 2, @intCast(batch));
        try setU64(k_bias, 3, @intCast(sl));
        const su: usize = @intCast(s);
        const want_prof = su < prof_n;
        var evg_arg: ?*P = null;
        var evr_arg: ?*P = null;
        var eva_arg: ?*P = null;
        var evb_arg: ?*P = null;
        if (want_prof) {
            evg_arg = &ev_grad[su];
            evr_arg = &ev_reduce[su];
            eva_arg = &ev_apply[su];
            evb_arg = &ev_bias[su];
        }
        try ck(clEnqueueNDRangeKernel(q, k_grad, 1, null, gws_items[0..].ptr, lws_items[0..].ptr, 0, null, evg_arg), "launch kg_seq_grad");
        const gws_params: [1]usize = .{GN_PARAMS};
        try ck(clEnqueueNDRangeKernel(q, k_reduce, 1, null, gws_params[0..].ptr, null, 0, null, evr_arg), "launch kg_reduce_grad");
        const gws_groups: [1]usize = .{G_GROUPS};
        try ck(clEnqueueNDRangeKernel(q, k_apply, 1, null, gws_groups[0..].ptr, null, 0, null, eva_arg), "launch kg_apply_step");
        const gws_bias: [1]usize = .{4 * 4}; // one work-item per (layer, expert)
        try ck(clEnqueueNDRangeKernel(q, k_bias, 1, null, gws_bias[0..].ptr, null, 0, null, evb_arg), "launch kg_update_bias");
        total_tokens += @intCast(n_tok_step);
        const print_every = @max(@divTrunc(steps, 10), 1);
        if (s == 0 or @rem(s + 1, print_every) == 0 or s + 1 == steps) {
            try ck(clEnqueueReadBuffer(q, mem_loss, 1, 0, st_items * 8, losses_host.ptr, 0, null, null), "read losses");
            var sum: f64 = 0.0;
            var b: usize = 0;
            while (b < st_items) : (b += 1) sum += losses_host[b];
            const avg = sum / @as(f64, @floatFromInt(st_items));
            if (s == 0) first_loss = avg;
            if (avg < best_loss) best_loss = avg;
            last_loss = avg;
            std.debug.print("  step={d} loss={e:.6}", .{ s + 1, avg });
            if (s + 1 == steps or @rem(s + 1, print_every * 5) == 0) {
                std.debug.print(" batch_loss={e:.6}\n", .{losses_host[0]});
            } else {
                std.debug.print("\n", .{});
            }
        }
    }
    try ck(clFinish(q), "clFinish(train)");
    const t1 = nowNs(io);

    // Kernel device-time breakdown from the profiling events.
    var seq_ns_sum: u64 = 0;
    var red_ns_sum: u64 = 0;
    var app_ns_sum: u64 = 0;
    var bias_ns_sum: u64 = 0;
    var su2: usize = 0;
    while (su2 < prof_n) : (su2 += 1) {
        var a: cl_ulong = 0;
        var b2: cl_ulong = 0;
        _ = clWaitForEvents(1, @ptrCast(&ev_grad[su2]));
        _ = clGetEventProfilingInfo(ev_grad[su2], CL_PROFILING_COMMAND_START, 8, &a, null);
        _ = clGetEventProfilingInfo(ev_grad[su2], CL_PROFILING_COMMAND_END, 8, &b2, null);
        seq_ns_sum += b2 - a;
        _ = clGetEventProfilingInfo(ev_reduce[su2], CL_PROFILING_COMMAND_START, 8, &a, null);
        _ = clGetEventProfilingInfo(ev_reduce[su2], CL_PROFILING_COMMAND_END, 8, &b2, null);
        red_ns_sum += b2 - a;
        _ = clGetEventProfilingInfo(ev_apply[su2], CL_PROFILING_COMMAND_START, 8, &a, null);
        _ = clGetEventProfilingInfo(ev_apply[su2], CL_PROFILING_COMMAND_END, 8, &b2, null);
        app_ns_sum += b2 - a;
        _ = clGetEventProfilingInfo(ev_bias[su2], CL_PROFILING_COMMAND_START, 8, &a, null);
        _ = clGetEventProfilingInfo(ev_bias[su2], CL_PROFILING_COMMAND_END, 8, &b2, null);
        bias_ns_sum += b2 - a;
        _ = clReleaseEvent(ev_grad[su2]);
        _ = clReleaseEvent(ev_reduce[su2]);
        _ = clReleaseEvent(ev_apply[su2]);
        _ = clReleaseEvent(ev_bias[su2]);
    }

    const train_ns: f64 = @floatFromInt(t1 - t0);
    const sec = train_ns / 1.0e9;
    const steps_per_s = @as(f64, @floatFromInt(steps)) / sec;
    const tokens_per_s = @as(f64, @floatFromInt(total_tokens)) / sec;
    std.debug.print("gpu_done: steps={d} batch={d} tokens={d} train_s={e:.4}\n", .{ steps, batch, total_tokens, sec });
    std.debug.print("gpu_loss: first={e:.6} final={e:.6} best={e:.6}\n", .{ first_loss, last_loss, best_loss });
    std.debug.print("gpu_speed: steps_per_s={d:.1} tokens_per_s={d:.1} ns_per_step={d:.1}\n", .{ steps_per_s, tokens_per_s, train_ns / @as(f64, @floatFromInt(steps)) });
    if (save_path) |sp| {
        const p_final = try alloc.alloc(f64, GN_PARAMS);
        try ck(clEnqueueReadBuffer(q, mem_p, 1, 0, GN_PARAMS * 8, p_final.ptr, 0, null, null), "read p(final)");
        const file = try std.Io.Dir.cwd().createFile(io, sp, .{ .truncate = true });
        defer file.close(io);
        try file.writeStreamingAll(io, std.mem.sliceAsBytes(p_final));
        std.debug.print("gpu_saved: p_flat_bytes={d} path={s}\n", .{ GN_PARAMS * 8, sp });
    }
    if (prof_n > 0) {
        const pf: f64 = @floatFromInt(prof_n);
        std.debug.print("gpu_kernel_ms: kg_seq_grad={d:.4} kg_reduce_grad={d:.4} kg_apply_step={d:.4} kg_update_bias={d:.4} prof_n={d}\n", .{
            @as(f64, @floatFromInt(seq_ns_sum)) / pf / 1.0e6,
            @as(f64, @floatFromInt(red_ns_sum)) / pf / 1.0e6,
            @as(f64, @floatFromInt(app_ns_sum)) / pf / 1.0e6,
            @as(f64, @floatFromInt(bias_ns_sum)) / pf / 1.0e6,
            prof_n,
        });
    }
}
