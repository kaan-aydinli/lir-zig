#!/usr/bin/env python3
"""Encode raw text corpora into KINETA KTS v1 token streams.

The native x86-64 Linux dialect used by pretrain_io.lir can read/write files
directly (see `pretrain_main.lir -- convert`). This host helper is kept for
scripts that want to rebuild the checked-in sample .kts files: it reads the
raw bytes, passes them as one argv value to the plain-Lir encoder
(kineta/src/pretrain_kts_tool.lir, which uses the project's own BLAKE3 and
KFT byte-fallback code), and writes the returned KTS v1 bytes.

Usage:
  python3 kineta/data/make_kts.py kineta/data/sample_pretrain.txt
  python3 kineta/data/make_kts.py kineta/data/sample_pretrain_val.txt
"""
from __future__ import annotations

import os
import struct
import subprocess
import sys
from pathlib import Path

MAGIC = b"KTSv01\x00\x00"
HEADER = 64
FOOTER = 32
LIR = os.environ.get("LIR", "zig-out/bin/lir")
TOOL = "kineta/src/pretrain_kts_tool.lir"


def encode(raw: bytes, root: Path) -> bytes:
    if b"\x00" in raw:
        raise ValueError("argv transport cannot carry NUL bytes; keep text inputs NUL-free")
    lir = root / LIR
    if not lir.exists():
        raise SystemExit(f"lir binary not found: {lir} (build first or set LIR=...)")
    args = [
        str(lir).encode(),
        b"run",
        str(root / TOOL).encode(),
        b"--",
        raw,
    ]
    proc = subprocess.run(args, cwd=root, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if proc.returncode != 0:
        sys.stderr.write(proc.stderr.decode("utf-8", "replace"))
        raise SystemExit(f"encoder failed with exit code {proc.returncode}")
    lines = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip()]
    if not lines:
        raise SystemExit("encoder produced no output")
    try:
        data = bytes.fromhex(lines[-1].decode("ascii"))
    except Exception as exc:
        raise SystemExit(f"invalid hex from encoder: {exc}") from exc
    verify(raw, data)
    return data


def verify(raw: bytes, data: bytes) -> None:
    expect_len = HEADER + 2 * len(raw) + FOOTER
    if len(data) != expect_len:
        raise SystemExit(f"length mismatch: got {len(data)}, want {expect_len}")
    if data[:8] != MAGIC:
        raise SystemExit("bad KTS magic")
    ver, width = struct.unpack_from("<II", data, 8)
    count, flags = struct.unpack_from("<QQ", data, 16)
    if (ver, width, count, flags) != (1, 2, len(raw), 0):
        raise SystemExit(f"bad KTS header fields: {(ver, width, count, flags)}")
    for i, b in enumerate(raw):
        tok = struct.unpack_from("<H", data, HEADER + 2 * i)[0]
        if tok != 9 + b:
            raise SystemExit(f"token mismatch at byte {i}: got {tok}, want {9 + b}")


def main(argv: list[str]) -> int:
    here = Path(__file__).resolve().parent
    root = here.parent.parent
    targets = [Path(a) for a in argv[1:]]
    if not targets:
        targets = [here / "sample_pretrain.txt", here / "sample_pretrain_val.txt"]
    for src in targets:
        src = src.resolve()
        raw = src.read_bytes()
        out = src.with_suffix(".kts")
        blob = encode(raw, root)
        out.write_bytes(blob)
        digest = blob[-FOOTER:].hex()
        print(f"{src.name}: {len(raw)} bytes -> {out.name}: {len(blob)} bytes, blake3={digest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
