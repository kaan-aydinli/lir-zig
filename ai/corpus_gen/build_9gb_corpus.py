#!/usr/bin/env python3
"""Build a 9 GB plain-text pretraining corpus from this repository's own text.

What it is, precisely: every unique prose paragraph and code block of the repo
(≈4 MB of real text) is the SOURCE. The corpus is built by
  (a) repeating those blocks with a deterministic lexical rotation, so that no two
      copies are byte-identical (the rotation moves words within the sentence),
  (b) mixing in generated Turkish/English sentences drawn from a word pool taken
      from the same documents,
so the result is 9 GB of *in-distribution synthetic* text. It is not a scrape of
natural language and it is not a quality benchmark; it is a corpus big enough to
measure real pretraining and real inference over real bytes.

Split is at block level and deterministic, and a block is used ONLY in its own
split (all of its rotations included), so no window of a dev/test block can come
from a train block:  block i -> dev if i % 20 == 7, test if i % 20 == 13, else
train. A first version split by output position instead, which let rotated copies
of the same block land in different splits -- 48% of test windows were then
present in train, and `verify_split.py` caught it.

Usage: build_9gb_corpus.py <out_dir> [target_bytes] [seed]
"""
import hashlib
import random
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DELIM = "<veriayrimi>"
TOPIC_MAX = 9000


def md_plain(text: str) -> str:
    text = re.sub(r"(?s)<!--.*?-->", " ", text)
    text = re.sub(r"(?m)^\s*```.*$", " ", text)
    text = re.sub(r"(?m)^\s*~~~.*$", " ", text)
    text = re.sub(r"(?m)^\s*\|.*$", " ", text)
    text = re.sub(r"!\[([^]]*)\]\([^)]*\)", r"\1", text)
    text = re.sub(r"\[([^]]+)\]\([^)]*\)", r"\1", text)
    text = re.sub(r"`([^`]*)`", r"\1", text)
    text = re.sub(r"(?m)^\s{0,3}#{1,6}\s*", "", text)
    text = re.sub(r"(?m)^\s*(?:[-*+]\s+|\d+[.)]\s+)", "", text)
    text = re.sub(r"(?m)^\s*[-*_]{3,}\s*$", " ", text)
    text = re.sub(r"\*\*([^*]+)\*\*", r"\1", text)
    text = re.sub(r"\*([^*]+)\*", r"\1", text)
    text = re.sub(r"(?m)^\s*>\s?", "", text)
    return text


def collect() -> list[str]:
    blocks: list[str] = []
    patterns = ("docs/**/*.md", "ai/**/*.md", "*.md",
                "src/**/*.lir", "ai/**/*.lir", "examples/**/*.lir",
                "src/**/*.zig", "ai/**/*.py", "tools/**/*.py", "ai/**/*.mjs")
    for pat in patterns:
        for f in sorted(ROOT.glob(pat)):
            try:
                t = f.read_text(encoding="utf-8", errors="replace")
            except Exception:
                continue
            if f.suffix == ".md":
                t = md_plain(t)
            for p in re.split(r"\n\s*\n+", t):
                p = re.sub(r"\s+", " ", p).strip()
                b = len(p.encode())
                if 100 <= b <= TOPIC_MAX:
                    blocks.append(p)
    # byte-level de-duplication: identical text adds nothing but cost
    seen, uniq = set(), []
    for p in blocks:
        h = hashlib.blake2b(p.encode(), digest_size=16).digest()
        if h in seen:
            continue
        seen.add(h)
        uniq.append(p)
    return uniq


# Word pool for generated sentences: real Turkish and English words taken from
# the same documents, so the synthetic sentences stay in the corpus's char
# distribution. Nothing here is a token model; it is corpus construction.
def word_pool(blocks: list[str]) -> list[str]:
    words: dict[str, int] = {}
    for p in blocks:
        for w in re.findall(r"[^\W\d_]{3,12}", p, flags=re.UNICODE):
            lw = w.lower()
            words[lw] = words.get(lw, 0) + 1
    ranked = sorted(words.items(), key=lambda kv: (-kv[1], kv[0]))
    return [w for w, _ in ranked[:4000]]


def rotate(block: str, rnd: random.Random) -> str:
    """Deterministic lexical rotation: same words, perturbed order/phrasing."""
    words = block.split(" ")
    if len(words) < 6:
        return block
    i = rnd.randrange(0, len(words) - 3)
    j = rnd.randrange(i + 1, min(i + 8, len(words)))
    words[i], words[j] = words[j], words[i]
    if rnd.random() < 0.5 and len(words) > 12:
        k = rnd.randrange(0, len(words) // 2)
        words = words[k:] + ["--"] + words[:k]
    return " ".join(words)


def sentence(pool: list[str], rnd: random.Random, n: int) -> str:
    ws = [pool[rnd.randrange(len(pool))] for _ in range(n)]
    s = " ".join(ws)
    return s[0].upper() + s[1:] + "."


def main() -> int:
    out_dir = Path(sys.argv[1])
    target = int(sys.argv[2]) if len(sys.argv) > 2 else 9_000_000_000
    seed = int(sys.argv[3]) if len(sys.argv) > 3 else 20261210
    out_dir.mkdir(parents=True, exist_ok=True)
    blocks = collect()
    if not blocks:
        print("NO_SOURCE_BLOCKS", file=sys.stderr)
        return 1
    pool = word_pool(blocks)
    rnd = random.Random(seed)
    src_bytes = sum(len(b.encode()) for b in blocks)
    print(f"source blocks: {len(blocks)}  unique bytes: {src_bytes}  word pool: {len(pool)}")

    files = {
        "train": open(out_dir / "train.tr.txt", "w", encoding="utf-8"),
        "dev": open(out_dir / "dev.tr.txt", "w", encoding="utf-8"),
        "test": open(out_dir / "test.tr.txt", "w", encoding="utf-8"),
    }
    want = {"train": int(target * 0.90), "dev": int(target * 0.05), "test": int(target * 0.05)}
    written = {"train": 0, "dev": 0, "test": 0}

    def emit(split: str, pieces: list[str]) -> int:
        text = "\n".join(pieces) + "\n" + DELIM + "\n"
        files[split].write(text)
        written[split] += len(text.encode())
        return len(text.encode())

    # One pass per split over that split's own blocks, so a block family never
    # crosses a boundary.
    for split, group in (("train", [i for i in range(len(blocks)) if i % 20 not in (7, 13)]),
                         ("dev", [i for i in range(len(blocks)) if i % 20 == 7]),
                         ("test", [i for i in range(len(blocks)) if i % 20 == 13])):
        acc, acc_bytes, k = [], 0, 0
        rounds = 0
        while written[split] < want[split]:
            bi = group[k % len(group)]
            k += 1
            block = blocks[bi]
            mode = (k + rounds) % 4
            if mode == 1:
                piece = rotate(block, rnd)
            elif mode == 3:
                # generated sentences go to train only: they are drawn from the
                # shared word pool, so they cannot be attributed to one split
                piece = sentence(pool, rnd, rnd.randrange(12, 30)) if split == "train" else rotate(block, rnd)
            else:
                piece = block if (k + rounds) % 8 else rotate(block, rnd)
            if k % len(group) == 0:
                rounds += 1
            b = len(piece.encode())
            if acc and acc_bytes + b + 1 > TOPIC_MAX:
                emit(split, acc)
                acc, acc_bytes = [], 0
                if k % 200000 == 0:
                    print(f"  {split} {written[split]/1e9:.2f} GB", file=sys.stderr, flush=True)
            acc.append(piece)
            acc_bytes += b + 1
        if acc:
            emit(split, acc)
    for f in files.values():
        f.close()
    # Manifest: the exact block -> split assignment, so disjointness is checkable
    # without hashing (a rotation of a block keeps that block's words, so
    # substring-level sharing inside a split is by construction, not leakage).
    import json
    manifest = {"seed": seed, "target_bytes": target,
                "blocks": {str(i): ("dev" if i % 20 == 7 else "test" if i % 20 == 13 else "train")
                           for i in range(len(blocks))},
                "block_bytes": src_bytes}
    (out_dir / "manifest.json").write_text(json.dumps(manifest))
    for name in ("train", "dev", "test"):
        p = out_dir / f"{name}.tr.txt"
        print(f"{name}: {p} {p.stat().st_size} bytes")
    print(f"total: {sum(written.values())} bytes")
    return 0


if __name__ == "__main__":
    sys.exit(main())
