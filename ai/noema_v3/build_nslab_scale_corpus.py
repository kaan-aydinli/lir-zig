"""Build a multi-megabyte synthetic SoA shard to exercise the 3-tier preloader.

The committed fixtures are 42-789 bytes, so no shard in the repository can
select a tier on size and none of them can show whether a page fault, a
`pread` and an `mmap` touch cost the same. This builder writes a shard large
enough that `RAM_MMAP` vs `IO_URING_DIRECT` vs `PREAD_RING` are *different*
code paths for a real reason.

Output goes to a caller-supplied directory (default `/tmp/nslab_scale`) and is
never committed: the byte layouts are identical to `build_locked_corpus.py`,
the content is synthetic, and a 16 MB fixture has no business in Git.

Usage:
  python3 ai/noema_v3/build_nslab_scale_corpus.py /tmp/nslab_scale 16777216
"""

from __future__ import annotations

import hashlib
import json
import struct
import sys
from pathlib import Path

PROV_TAGS = [3, 1, 2, 4, 0]  # VERIFIED_KHG, USER_INPUT, UNTRUSTED_SOURCE, HYPOTHESIS, SYSTEM_POLICY
WEIGHT_PALETTE = [1.0, 0.5, 0.25, 2.0, 0.125, 3.5, 1e-3, 0.0, 7.0, 0.0625, 100.0, 1.0 / 3.0]


def fnv1a64(data: bytes) -> int:
    h = 0xCBF29CE484222325
    for b in data:
        h ^= b
        h = (h * 0x100000001B3) & 0xFFFFFFFFFFFFFFFF
    return h


def main() -> int:
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("/tmp/nslab_scale")
    target = int(sys.argv[2]) if len(sys.argv) > 2 else 16 * 1024 * 1024
    out.mkdir(parents=True, exist_ok=True)

    # Deterministic pseudo-English text: a repeating token pool keeps the byte
    # distribution skewed (like real prose) while staying reproducible.
    pool = (
        b"the quick brown fox jumps over a lazy dog while "
        b"veri akisi sabit ve tekrarlanabilir olmali "
        b"noema v3 pretraining stream integrity check "
    )
    stream_parts: list[bytes] = []
    prov = bytearray()
    weights: list[float] = []
    docs: list[tuple[int, int, int, int]] = []
    reset_offsets: set[int] = set()

    cur = 0
    seed = 0x12345678
    while cur < target:
        seed = (seed * 1103515245 + 12345) & 0x7FFFFFFF
        # 200..4200 byte documents, boundary-aligned like the real builders
        n = 200 + (seed % 4000)
        start = (seed >> 8) % len(pool)
        raw = (pool[start:] + pool[:start])
        raw = (raw * (n // len(raw) + 1))[:n]
        tag = PROV_TAGS[len(docs) % len(PROV_TAGS)]
        reset_offsets.add(cur)
        stream_parts.append(raw)
        prov.extend(bytes([tag]) * n)
        for i in range(n):
            weights.append(WEIGHT_PALETTE[(len(docs) * 3 + i) % len(WEIGHT_PALETTE)])
        docs.append(
            (
                cur,
                n,
                int(hashlib.sha256(b"scale_doc_%d" % len(docs)).hexdigest()[:16], 16),
                fnv1a64(raw),
            )
        )
        cur += n

    stream = b"".join(stream_parts)
    total_n = len(stream)
    reset_buf = bytearray((total_n + 7) // 8)
    for roff in reset_offsets:
        reset_buf[roff // 8] |= 1 << (7 - (roff % 8))
    weight_buf = struct.pack(f"<{total_n}f", *weights)
    docs_buf = struct.pack("<4sIQ", b"NV3D", 3, len(docs)) + b"".join(
        struct.pack("<QQQQ", *rec) for rec in docs
    )

    payload = {
        "stream.bin": stream,
        "prov.bin": bytes(prov),
        "reset.bit": bytes(reset_buf),
        "weight.bin": weight_buf,
        "docs.idx": docs_buf,
    }
    meta_files = {}
    for name, content in payload.items():
        (out / name).write_bytes(content)
        meta_files[name] = {
            "byte_length": len(content),
            "sha256": hashlib.sha256(content).hexdigest(),
        }
    meta = {
        "version": "3.0.0",
        "shard_id": "nslab_scale",
        "num_docs": len(docs),
        "num_bytes": total_n,
        "files": meta_files,
    }
    (out / "shard_meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")

    print(f"wrote {out}")
    print(f"  tokens {total_n} ({total_n / 1048576:.2f} MiB)")
    print(f"  docs   {len(docs)}")
    print(f"  stream {len(stream)} B, weight {len(weight_buf)} B, prov {len(prov)} B")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
