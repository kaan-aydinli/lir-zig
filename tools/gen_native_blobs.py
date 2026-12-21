#!/usr/bin/env python3
"""Build every native kernel blob and check the two invariants they must hold.

Usage:
    python3 tools/gen_native_blobs.py

For each kernel in KERNELS it runs:

    zig build-obj tools/<src> -OReleaseFast -fPIC -target x86_64-linux-gnu
        -mcpu=<cpu> -fno-unwind-tables
    objcopy -O binary --only-section=.text <obj> src/bootstrap/<out>.bin

then asserts, and fails the run if either check fails:

  * **0 relocations in `.text`.** The blob is copied to an address chosen at
    link time, so any relocation left in it is a jump into the wrong place.
    `objdump -r --section=.text` must report nothing.
  * **0 VEX instructions in every `-mcpu=x86_64` blob.** A scalar fallback that
    contains a VEX encoding is not a fallback: it faults on exactly the CPU it
    exists for. The byte `c4`/`c5` is not the test (it also appears as a ModRM
    byte); the test is the disassembled mnemonic, which is what this checks.

It also rewrites the exact `comptime` byte-length assertions in
`src/bootstrap/gemm_blob.zig` so a stale blob fails the build rather than
shifting every relocation target silently.
"""
import os
import re
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ZIG = os.environ.get("ZIG", "zig")

# (source, cpu, output blob)
KERNELS = [
    ("gemm_avx2_native.zig", "x86_64_v3", "gemm_avx2_text.bin"),
    ("gemm_scalar_native.zig", "x86_64", "gemm_scalar_text.bin"),
    ("ce_head_avx2_native.zig", "x86_64_v3", "ce_head_avx2_text.bin"),
    ("ce_head_scalar_native.zig", "x86_64", "ce_head_scalar_text.bin"),
    ("swiglu_fwd_avx2_native.zig", "x86_64_v3", "swiglu_fwd_avx2_text.bin"),
    ("swiglu_fwd_scalar_native.zig", "x86_64", "swiglu_fwd_scalar_text.bin"),
    ("swiglu_bwd_avx2_native.zig", "x86_64_v3", "swiglu_bwd_avx2_text.bin"),
    ("swiglu_bwd_scalar_native.zig", "x86_64", "swiglu_bwd_scalar_text.bin"),
    ("dwconv1d_fwd_avx2_native.zig", "x86_64_v3", "dwconv1d_fwd_avx2_text.bin"),
    ("dwconv1d_fwd_scalar_native.zig", "x86_64", "dwconv1d_fwd_scalar_text.bin"),
    ("dwconv1d_bwd_avx2_native.zig", "x86_64_v3", "dwconv1d_bwd_avx2_text.bin"),
    ("dwconv1d_bwd_scalar_native.zig", "x86_64", "dwconv1d_bwd_scalar_text.bin"),
    ("win_attn_fwd_avx2_native.zig", "x86_64_v3", "win_attn_fwd_avx2_text.bin"),
    ("win_attn_fwd_scalar_native.zig", "x86_64", "win_attn_fwd_scalar_text.bin"),
    ("win_attn_bwd_avx2_native.zig", "x86_64_v3", "win_attn_bwd_avx2_text.bin"),
    ("win_attn_bwd_scalar_native.zig", "x86_64", "win_attn_bwd_scalar_text.bin"),
    # @vnni_dot_u8_i8: the AVX-512_VNNI build needs the v4 baseline plus the
    # avx512vnni feature; its CPUID/XGETBV gate lives in kor/native.zig.
    ("vnni_dot_avx512_native.zig", "x86_64_v4+avx512vnni", "vnni_dot_avx512_text.bin"),
    ("vnni_dot_scalar_native.zig", "x86_64", "vnni_dot_scalar_text.bin"),
]

# (blob file in src/bootstrap, zig module that pins its length)
LEN_MODULE = {
    "gemm_avx2_text.bin": "gemm_blob.zig",
    "gemm_scalar_text.bin": "gemm_blob.zig",
    "ce_head_avx2_text.bin": "ce_head_blob.zig",
    "ce_head_scalar_text.bin": "ce_head_blob.zig",
    "swiglu_fwd_avx2_text.bin": "swiglu_blob.zig",
    "swiglu_fwd_scalar_text.bin": "swiglu_blob.zig",
    "swiglu_bwd_avx2_text.bin": "swiglu_blob.zig",
    "swiglu_bwd_scalar_text.bin": "swiglu_blob.zig",
    "dwconv1d_fwd_avx2_text.bin": "dwconv1d_blob.zig",
    "dwconv1d_fwd_scalar_text.bin": "dwconv1d_blob.zig",
    "dwconv1d_bwd_avx2_text.bin": "dwconv1d_blob.zig",
    "dwconv1d_bwd_scalar_text.bin": "dwconv1d_blob.zig",
    "win_attn_fwd_avx2_text.bin": "win_attn_blob.zig",
    "win_attn_fwd_scalar_text.bin": "win_attn_blob.zig",
    "win_attn_bwd_avx2_text.bin": "win_attn_blob.zig",
    "win_attn_bwd_scalar_text.bin": "win_attn_blob.zig",
    "vnni_dot_avx512_text.bin": "vnni_blob.zig",
    "vnni_dot_scalar_text.bin": "vnni_blob.zig",
}


def run(argv):
    return subprocess.run(argv, cwd=ROOT, capture_output=True, text=True)


def main() -> int:
    ok = True
    sizes = {}
    for src, cpu, out in KERNELS:
        # zig build-obj writes into the cwd, named after the basename
        obj = os.path.join(ROOT, src.replace(".zig", ".o"))
        r = run([ZIG, "build-obj", os.path.join("tools", src), "-OReleaseFast", "-fPIC",
                 "-target", "x86_64-linux-gnu", f"-mcpu={cpu}", "-fno-unwind-tables"])
        if r.returncode != 0:
            print(f"FAIL {src}: build failed\n{r.stderr}", file=sys.stderr)
            ok = False
            continue

        rel = run(["objdump", "-r", obj, "--section=.text"])
        n_rel = len(re.findall(r"R_X86_64", rel.stdout))
        if n_rel != 0:
            print(f"FAIL {src}: {n_rel} .text relocations (must be 0)", file=sys.stderr)
            print(rel.stdout[:2000], file=sys.stderr)
            ok = False

        if cpu == "x86_64":
            raw = os.path.join("tools", src.replace(".zig", ".bin"))
            run(["objcopy", "-O", "binary", "--only-section=.text", obj, raw])
            dis = subprocess.run(
                ["objdump", "-D", "-b", "binary", "-m", "i386:x86-64", "-M", "intel", raw],
                cwd=ROOT, capture_output=True, text=True).stdout
            vex = sorted(set(re.findall(r"\bv[a-z0-9]+\b", dis)))
            if vex:
                print(f"FAIL {src}: {len(vex)} VEX mnemonics in a baseline blob: {vex[:8]}",
                      file=sys.stderr)
                ok = False
            os.remove(raw)

        dest = os.path.join(ROOT, "src", "bootstrap", out)
        run(["objcopy", "-O", "binary", "--only-section=.text", obj, dest])
        sizes[out] = os.path.getsize(dest)
        print(f"ok   {src:<26} cpu={cpu:<10} relocs={n_rel} -> {out} ({sizes[out]} bytes)")
        os.remove(obj)

    # Pin the lengths in the module that embeds each blob.
    for mod in sorted(set(LEN_MODULE.values())):
        blob_zig = os.path.join(ROOT, "src", "bootstrap", mod)
        text = open(blob_zig).read()
        for out, n in sizes.items():
            if LEN_MODULE.get(out) != mod:
                continue
            ident = out.replace("_text.bin", "")
            text = re.sub(rf"pub const {ident}_len: usize = \d+;",
                          f"pub const {ident}_len: usize = {n};", text)
        open(blob_zig, "w").write(text)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
