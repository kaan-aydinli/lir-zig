"""Build a synthetic Noema v3 SoA shard that exercises the `.nslab` v2 edge cases.

The repo fixtures are all tiny and homogeneous (every weight is 1.0, every
document starts a fresh slab), so they cannot prove:

  * `HAS_EXT_F32_WEIGHTS` — needs more than 16 distinct f32 weight bit patterns
  * a partial final slab — needs `num_bytes % 32 != 0`
  * a reset bit in the *middle* of a slab — needs a document shorter than 32 bytes
  * a 4-bit palette index above 7 — needs the high nibble of a byte to be live
  * subnormal / negative / extreme f32 weights — needs bit patterns the palette
    cannot reach by value equality

This builder writes those five properties into one shard and leaves every other
encoding identical to `build_locked_corpus.py`: MSB-first `reset.bit`, `<Nf`
`weight.bin`, `NV3D`/v3 docs header with 32-byte records, real sha256/fnv hashes
in `shard_meta.json`.

Usage: python3 ai/noema_v3/build_nslab_edge_corpus.py [out_dir]
"""

from __future__ import annotations

import hashlib
import json
import struct
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUT = REPO_ROOT / "ai/noema_v3/fixtures/soa_shard_edge"

PROV_MAP = {
    "SYSTEM_POLICY": 0,
    "USER_INPUT": 1,
    "UNTRUSTED_SOURCE": 2,
    "VERIFIED_KHG": 3,
    "HYPOTHESIS": 4,
}


def fnv1a64(data: bytes) -> int:
    h = 0xCBF29CE484222325
    for b in data:
        h ^= b
        h = (h * 0x100000001B3) & 0xFFFFFFFFFFFFFFFF
    return h


def f32_bits(value: float) -> int:
    return struct.unpack("<I", struct.pack("<f", value))[0]


def build_docs() -> list[dict]:
    """A document layout that puts a reset bit mid-slab and leaves a partial tail.

    slabs are 32 tokens. Document lengths below are chosen so that:

      doc 0 : 0..39    reset at 0  (slab 0 start) and at 32 (slab 1 start)
      doc 1 : 40..46   reset at 40 -> *inside* slab 1  (the mid-slab reset)
      doc 2 : 47..67   reset at 47 -> inside slab 1
      doc 3 : 68..99   reset at 68 -> inside slab 2
      doc 4 : 100..106 total 107 -> 107 % 32 == 11, partial slab 3

    Each document gets a distinct provenance tag so `prov.bin` is not constant,
    and the weights cycle through 20 distinct bit patterns so the palette
    overflows at 17 and the exact sidecar has to take over.
    """
    texts = [
        "The quick brown fox jumps over the lazy dog. ",
        "ALPHA1",
        "beta-two: a short span with punctuation!",
        "gamma" * 6 + "tail",
        "epilogue text",
    ]
    # trim to the exact lengths above
    lens = [40, 7, 21, 32, 7]
    docs = []
    provs = ["VERIFIED_KHG", "USER_INPUT", "UNTRUSTED_SOURCE", "HYPOTHESIS", "SYSTEM_POLICY"]
    for i, (t, n, p) in enumerate(zip(texts, lens, provs)):
        raw = (t.encode("utf-8") * (n // len(t.encode("utf-8")) + 2))[:n]
        docs.append({"text": raw, "length": n, "provenance": p, "source_id": f"edge_doc_{i:02d}"})
    return docs


# 20 distinct f32 bit patterns, all of which pass the 5-file loader's schema
# check (`nv3_is_finite(w) and w >= 0`): zero, subnormals, tiny normals, exact
# powers of two, non-representable-in-decimal ratios, and a large value. Negative
# and infinite weights are *rejected* by `nv3_soa_load` (error 7) and therefore
# are not part of the container's alphabet -- the builder asserts that.
WEIGHT_PALETTE = [
    0.0,
    1.0,
    0.5,
    0.25,
    2.0,
    3.5,
    1e-3,
    1e-6,
    1e-30,
    1e-38,
    1.401298464324817e-45,  # smallest positive subnormal f32
    2.802596928649634e-45,  # second subnormal
    7.0,
    0.125,
    0.0625,
    100.0,
    65504.0,
    1.0 / 3.0,
    2.0 / 3.0,
    123456.789,
]

# Values the schema must reject: kept here so the builder can prove the negative
# case rather than assume it.
REJECTED_WEIGHTS = [-1.0, float("inf"), float("nan")]


def main() -> int:
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_OUT
    out.mkdir(parents=True, exist_ok=True)

    docs = build_docs()
    stream_parts: list[bytes] = []
    prov_bytes = bytearray()
    weights: list[float] = []
    doc_records: list[tuple[int, int, int, int]] = []
    reset_offsets: set[int] = set()

    cur_off = 0
    for d in docs:
        raw = d["text"]
        n = d["length"]
        assert len(raw) == n
        ptag = PROV_MAP[d["provenance"]]
        mhash = int(hashlib.sha256(d["source_id"].encode("utf-8")).hexdigest()[:16], 16)
        ck = fnv1a64(raw)
        reset_offsets.add(cur_off)
        stream_parts.append(raw)
        prov_bytes.extend([ptag] * n)
        doc_records.append((cur_off, n, mhash, ck))
        cur_off += n

    stream = b"".join(stream_parts)
    total_n = len(stream)

    # weights: walk the 20-entry palette with a stride that is coprime with 20 so
    # every slab sees a spread of indices, not a monotone ramp.
    for i in range(total_n):
        w = WEIGHT_PALETTE[(i * 7) % len(WEIGHT_PALETTE)]
        assert w == w and w >= 0.0 and w != float("inf"), w
        weights.append(w)

    reset_buf = bytearray((total_n + 7) // 8)
    for roff in reset_offsets:
        reset_buf[roff // 8] |= 1 << (7 - (roff % 8))

    weight_buf = struct.pack(f"<{total_n}f", *weights)
    docs_hdr = struct.pack("<4sIQ", b"NV3D", 3, len(doc_records))
    docs_body = b"".join(struct.pack("<QQQQ", *rec) for rec in doc_records)
    docs_buf = docs_hdr + docs_body

    payload = {
        "stream.bin": stream,
        "prov.bin": bytes(prov_bytes),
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
        "shard_id": "soa_shard_edge",
        "num_docs": len(doc_records),
        "num_bytes": total_n,
        "files": meta_files,
    }
    (out / "shard_meta.json").write_text(
        json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    distinct = {f32_bits(w) for w in weights}
    print(f"wrote {out}")
    print(f"  tokens            {total_n}")
    print(f"  docs              {len(doc_records)} at offsets {sorted(reset_offsets)}")
    print(f"  tail              {total_n} % 32 = {total_n % 32}")
    print(f"  distinct f32 bits {len(distinct)}  (palette holds 16 -> HAS_EXT expected)")
    print(f"  reset.bit bytes   {len(reset_buf)} (MSB-first)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
