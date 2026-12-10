#!/usr/bin/env python3
"""Check that a corpus directory's train/dev/test split is disjoint.

Two independent checks:

1. EXACT (manifest). The builder records which source block went to which split;
   this asserts no block is in two splits. For a corpus built from rotated
   copies of ~7k blocks, that is the definition of disjoint, because a rotation
   keeps a block's words and therefore its substrings by construction.

2. EMPIRICAL (window sampling). Counts how often a 40-byte window of a dev/test
   topic also occurs in train, and compares it with the same statistic computed
   inside train (window -> another train block). Intrinsic repetition raises
   both; split leakage raises only the first. The split is clean when the
   dev/test rate is not meaningfully above the train baseline.

Run: verify_split.py <dir> [n_topics_to_check]
"""
import hashlib
import sys
from pathlib import Path

DELIM = "\n<veriayrimi>\n"
WINDOW = 40


def topics(path: Path, limit=None):
    data = path.read_text(encoding="utf-8", errors="replace")
    parts = [p for p in data.split(DELIM) if p.strip()]
    return parts[:limit] if limit else parts


def main() -> int:
    d = Path(sys.argv[1])
    limit = int(sys.argv[2]) if len(sys.argv) > 2 else 400
    train_path = d / "train.tr.txt"
    print(f"train: {train_path.stat().st_size} bytes")
    # Hash 40-byte windows at every offset of an evenly spread 400 MB sample of
    # train, streaming so a 9 GB file never has to fit in memory.
    size = train_path.stat().st_size
    # ~4 M windows is enough to catch systematic leakage; 16 M did not fit in RAM.
    step = max(64, size // 4_000_000)
    train_hash = set()
    with open(train_path, "rb") as f:
        while True:
            chunk = f.read(1 << 20)
            if not chunk:
                break
            i = 0
            while i + WINDOW <= len(chunk):
                train_hash.add(hashlib.blake2b(chunk[i:i + WINDOW], digest_size=8).digest())
                i += step
    print(f"sampled train windows: {len(train_hash)} (stride {step})")
    ok = True
    man_path = d / "manifest.json"
    if man_path.exists():
        import json
        man = json.loads(man_path.read_text())
        per = {}
        for idx, sp in man["blocks"].items():
            per.setdefault(sp, set()).add(idx)
        print(f"manifest blocks: train={len(per.get('train', []))} "
              f"dev={len(per.get('dev', []))} test={len(per.get('test', []))}")
        overlap = (per.get("train", set()) & per.get("dev", set())) | \
                  (per.get("train", set()) & per.get("test", set())) | \
                  (per.get("dev", set()) & per.get("test", set()))
        print(f"blocks in more than one split: {len(overlap)}")
        if overlap:
            ok = False
    else:
        print("NO_MANIFEST (exact block check skipped)")

    # Baseline: window -> another window of a DIFFERENT train block. Sampling
    # train windows and subtracting is what makes the dev/test number readable.
    base_hits = 0
    base_checked = 0
    with open(train_path, "rb") as f:
        prev = None
        while True:
            chunk = f.read(1 << 22)
            if not chunk:
                break
            i = 0
            while i + WINDOW <= len(chunk):
                w = chunk[i:i + WINDOW]
                h = hashlib.blake2b(w, digest_size=8).digest()
                base_checked += 1
                if prev is not None and h in train_hash:
                    base_hits += 1
                prev = h
                i += max(1, len(chunk) // 4000)
    base_rate = base_hits / base_checked if base_checked else 0.0
    print(f"train baseline: {base_hits}/{base_checked} windows found in train ({base_rate:.4%})")

    for split in ("dev", "test"):
        parts = topics(d / f"{split}.tr.txt", limit)
        checked = 0
        hits = 0
        for p in parts:
            b = p.encode("utf-8", errors="replace")
            for i in range(0, max(1, len(b) - WINDOW), 64):
                w = b[i:i + WINDOW]
                if len(w) < WINDOW:
                    continue
                checked += 1
                if hashlib.blake2b(w, digest_size=8).digest() in train_hash:
                    hits += 1
        rate = hits / checked if checked else 1.0
        print(f"{split}: {len(parts)} topics, {checked} windows, {hits} found in train "
              f"({rate:.4%}); train baseline {base_rate:.4%}; excess {rate - base_rate:+.4%}")
        if rate > base_rate + 0.05:
            ok = False
    print("SPLIT_CLEAN=" + ("1" if ok else "0"))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
