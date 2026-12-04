#!/usr/bin/env python3
"""Builds a large deterministic Turkish pretraining corpus for NOEMA v3 scaling runs.

Why this file exists
--------------------
The largest corpus committed to this repository is 582 KB
(`ai/noema-training/pretrain_corpus_large.tr.txt`), and the trainer's locked
corpus is 646 bytes / 6 documents. Scaling questions ("does ingest clip at 600
MB?", "where are the ceilings?") cannot be answered with those, and this
environment has no route to a real web-scale Turkish dump: outbound access is
limited to github.com, codeload.github.com, api.github.com, registry.npmjs.org,
pypi.org and files.pythonhosted.org.

So this script does the honest thing: it harvests every Turkish sentence that
already exists in the repository (prose corpora, the topic tables in the other
corpus builders, Turkish documentation lines), deduplicates them, and then
recombines them into `<veriayrimi>`-delimited documents until the requested byte
target is reached. The output is *synthetic at document level and real at
sentence level*: every sentence is human-written Turkish from this repository,
every document is a fresh combination of them. With a pool of ~2.6k sentences and
6 sentences per document the collision probability at 600k documents is ~4e-6,
so documents are effectively unique while sentence-level repetition is total.
That distinction matters when reading the results: n-gram/atom statistics scale
with the *pool*, not with the byte count, while ingest, streaming, shard and
memory behaviour scale with the byte count, which is what this corpus is for.

Everything is deterministic: same seed, same pool, same output bytes.

Usage
-----
    python3 ai/noema_v3/build_pretrain_corpus_at_scale.py \
        --out /tmp/corpus_600mb.tr.txt --target-bytes 600000000
    python3 ai/noema_v3/build_pretrain_corpus_at_scale.py \
        --out /tmp/corpus_8mb.tr.txt --target-bytes 8000000   # scaling probe
"""
import argparse
import hashlib
import pathlib
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
DELIM = "<veriayrimi>"
MIN_SENT_CHARS = 30
MAX_SENT_CHARS = 900
SENTS_PER_DOC = (4, 9)

PROSE_SOURCES = [
    "ai/noema-training/pretrain_corpus_large.tr.txt",
    "ai/noema-training/pretrain_corpus.tr.txt",
    "ai/noema_v3/corpus_prod_foundation.tr.txt",
]
TR_CHARS = re.compile(r"[çğıöşüÇĞİÖŞÜ]")
CODEISH = re.compile(r"[`{}\[\]|_]|\bdef \b|\bimport \b|^fn |-->")


def harvest():
    """Every Turkish sentence in the repository: prose corpora, the topic tables
    inside the corpus builders, all markdown, and Turkish comments/strings in the
    LIR sources. Deduplicated and sorted, so the pool is reproducible."""
    pool = set()
    for rel in PROSE_SOURCES:
        p = ROOT / rel
        if p.exists():
            pool.update(split_sentences(p.read_text(encoding="utf-8", errors="replace")))
    for p in sorted(ROOT.glob("ai/**/*.py")):
        try:
            t = p.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        for m in re.findall(r'"([^"]{%d,})"' % MIN_SENT_CHARS, t):
            if TR_CHARS.search(m) and not CODEISH.search(m):
                pool.update(split_sentences(m))
    nmd = nlir = 0
    for pat, is_md in (("*.md", True), ("*.lir", False)):
        for p in sorted(ROOT.rglob(pat)):
            if ".git" in p.parts:
                continue
            try:
                t = p.read_text(encoding="utf-8", errors="replace")
            except OSError:
                continue
            got = []
            lines = t.splitlines() if is_md else []
            for ln in lines:
                ln = ln.strip()
                if len(ln) >= MIN_SENT_CHARS and TR_CHARS.search(ln) and not CODEISH.search(ln):
                    ln = re.sub(r"^[#>*\-\d.\s]+", "", ln).strip()
                    ln = re.sub(r"\*\*|\*", "", ln)
                    if len(ln) >= MIN_SENT_CHARS:
                        got += split_sentences(ln)
            for m in re.findall(r"//\s*(.{%d,})" % MIN_SENT_CHARS, t):
                if TR_CHARS.search(m) and not CODEISH.search(m):
                    got += split_sentences(m)
            for m in re.findall(r'"([^"]{%d,})"' % MIN_SENT_CHARS, t):
                if TR_CHARS.search(m) and not CODEISH.search(m):
                    got += split_sentences(m)
            if got:
                if is_md:
                    nmd += 1
                else:
                    nlir += 1
                pool.update(got)
    print("kaynak: prose=%d, markdown=%d, lir=%d" % (len(PROSE_SOURCES), nmd, nlir), file=sys.stderr)
    return sorted(pool)


def split_sentences(text):
    text = text.replace(DELIM, " ")
    text = re.sub(r"\s+", " ", text)
    out = []
    for part in re.split(r"(?<=[.!?]) ", text):
        part = part.strip()
        if MIN_SENT_CHARS <= len(part) <= MAX_SENT_CHARS and TR_CHARS.search(part):
            out.append(part)
    return out


def deterministic_stream(rng_seed, pool, target_bytes, out_path, report_every, parts=1):
    """Writes documents until target_bytes is reached. No doc is truncated:
    the file ends on a document boundary at or just past the target.

    With parts > 1 the same deterministic document stream is written to
    `out_path` split into N sibling files (`<stem>.part00<ext>` ...), each
    closed on a document boundary at or just past target_bytes/parts. Splitting
    here rather than afterwards is deliberate: a 600 MB corpus cannot be
    re-split in memory on a 3.9 GB host (the naive read+split is itself
    OOM-killed), and the trainer needs document-boundary-safe pieces."""
    """Writes documents until target_bytes is reached. No doc is truncated:
    the file ends on a document boundary at or just past the target."""
    import random
    rng = random.Random(rng_seed)
    n = len(pool)
    written = 0
    docs = 0
    dup = 0
    seen = 0                      # doc hashes kept only when parts == 1
    doc_hashes = set() if parts == 1 else None
    part_target = -(-target_bytes // parts) if parts else target_bytes
    part_i = 0
    part_bytes = 0
    part_docs = 0
    part_info = []

    def open_part(i):
        if parts == 1:
            return out_path.open("w", encoding="utf-8")
        q = out_path.parent / ("%s.part%02d%s" % (out_path.stem, i, out_path.suffix or ".txt"))
        return q.open("w", encoding="utf-8")

    fh = open_part(0)
    try:
        while written < target_bytes:
            k = rng.randint(*SENTS_PER_DOC)
            idx = [rng.randrange(n) for _ in range(k)]
            body = " ".join(pool[i] for i in idx)
            if doc_hashes is not None:
                h = hashlib.sha1(body.encode("utf-8")).digest()[:8]
                if h in doc_hashes:
                    dup += 1
                else:
                    doc_hashes.add(h)
            chunk = (DELIM if part_docs else "") + body
            fh.write(chunk)
            nb = len(chunk.encode("utf-8"))
            written += nb
            part_bytes += nb
            docs += 1
            part_docs += 1
            if report_every and docs % report_every == 0:
                print("  ... %d doc, %.1f MB" % (docs, written / 1e6), file=sys.stderr, flush=True)
            if parts > 1 and part_bytes >= part_target and written < target_bytes:
                part_info.append((part_i, part_docs, part_bytes))
                fh.close()
                part_i += 1
                part_bytes = 0
                part_docs = 0
                fh = open_part(part_i)
    finally:
        fh.close()
    part_info.append((part_i, part_docs, part_bytes))
    return written, docs, dup, part_info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--target-bytes", type=int, required=True)
    ap.add_argument("--seed", type=int, default=20261126)
    ap.add_argument("--report-every", type=int, default=0)
    ap.add_argument("--dump-pool", metavar="PATH", default=None,
                    help="write the harvested sentence pool to PATH and exit")
    ap.add_argument("--pool-file", metavar="PATH", default=None,
                    help="read the sentence pool from PATH instead of harvesting the repository")
    ap.add_argument("--parts", type=int, default=1,
                    help="split the deterministic stream into N document-boundary-safe files")
    ap.add_argument("--pool-only", action="store_true",
                    help="print pool statistics and exit without writing")
    a = ap.parse_args()

    if a.pool_file:
        pf = pathlib.Path(a.pool_file)
        pool = [ln for ln in pf.read_text(encoding="utf-8").split("\n") if ln.strip()]
        print("havuz dosyasi: %s (%d cumle)" % (pf, len(pool)), file=sys.stderr)
    else:
        pool = harvest()
        print("UYARI: havuz repo durumuna baglidir (uretici tum .md/.lir/.py dosyalarini tarar).\n"
              "       Tekrar uretilebilir bir corpus icin --pool-file ile sabitlenmis bir havuz\n"
              "       kullanin; snapshot almak icin --dump-pool.", file=sys.stderr)
    if a.dump_pool:
        pathlib.Path(a.dump_pool).write_text("\n".join(pool) + "\n", encoding="utf-8")
        print("havuz yazildi: %s (%d cumle)" % (a.dump_pool, len(pool)))
        return
    pool_bytes = sum(len(s.encode("utf-8")) + 1 for s in pool)
    print("pool: %d benzersiz cumle, %d B (%.1f KB)" % (len(pool), pool_bytes, pool_bytes / 1024))
    if len(pool) < 100:
        raise SystemExit("havuz cok kucuk (%d) - uretim durduruldu" % len(pool))
    if a.pool_only:
        for s in pool[:3]:
            print("  ornek: %s" % (s[:110] + ("..." if len(s) > 110 else "")))
        return
    ratio = a.target_bytes / max(1, pool_bytes)
    print("hedef: %d B (%.1f MB) = havuzun %.0f kati" % (a.target_bytes, a.target_bytes / 1e6, ratio))
    out = pathlib.Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    written, docs, dup, part_info = deterministic_stream(
        a.seed, pool, a.target_bytes, out, a.report_every, a.parts)
    if a.parts == 1:
        real = out.stat().st_size
        print("yazildi: %s" % out)
    else:
        real = sum((out.parent / ("%s.part%02d%s" % (out.stem, i, out.suffix or ".txt"))).stat().st_size
                   for i, _, _ in part_info)
        print("yazildi: %s.part00..%02d%s (%d parca)" % (out.stem, len(part_info) - 1, out.suffix or ".txt", len(part_info)))
    print("  doc=%d  byte=%d (%.1f MB)  hedef asimi=%+d B  tekrar eden doc=%d"
          % (docs, real, real / 1e6, real - a.target_bytes, dup))
    if a.parts == 1:
        print("  ort doc boyutu=%.0f B  corpus_sha256=%s"
              % (real / max(1, docs), hashlib.sha256(out.read_bytes()).hexdigest()[:16]))
    else:
        tot = 0
        for i, d, b in part_info:
            q = out.parent / ("%s.part%02d%s" % (out.stem, i, out.suffix or ".txt"))
            sz = q.stat().st_size
            tot += sz
            print("  %s  doc=%8d  byte=%10d (%.1f MB)" % (q.name, d, sz, sz / 1e6))
        print("  PARCA=%d  TOPLAM=%d B  hedef=%d B  fark=%+d B"
              % (len(part_info), tot, a.target_bytes, tot - a.target_bytes))
        print("  ort doc boyutu=%.0f B" % (tot / max(1, docs)))


if __name__ == "__main__":
    main()
