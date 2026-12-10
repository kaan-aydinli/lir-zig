# `ai/perf` — throughput instruments

Run these against the freshly built `zig-out/bin/lir`:

```sh
./zig-out/bin/lir run ai/perf/probe_big_records.lir --backend=native
./zig-out/bin/lir run ai/perf/pretrain_throughput.lir --backend=native
```

## `pretrain_throughput.lir` — the gate

The one number that matters for pretraining speed: corpus bytes trained per
second, measured in-process with `@time_ns`, warm-up excluded.

| key | meaning |
| --- | --- |
| `PT_<LABEL>_MBPS` | corpus megabytes per second |
| `PT_<LABEL>_US_REC` | microseconds per record |
| `PT_<LABEL>_GATE` | `1` if `US_REC` is inside the shape's budget |
| `PT_SCALE_16X_*` | bytes/records/seconds of the multi-megabyte end-to-end run |
| `PT_RESULT` | `OK` / `FAIL`; the process exits 1 on `FAIL` |

Shapes: `SYNTH_64K`, `SYNTH_1M` (1 MiB records), `SYNTH_1M_MC4` (macro cap 4,
what the topic trainer runs), `SYNTH_W512` (256 cards, `d=16`), `SYNTH_W2048`
(1024 cards, `d=32`), `REAL_CORPUS` (the committed authoring corpus, pack +
auto-macro train), `SCALE_16X` (16 copies of it, ~9.3 MB of records).

The gate is on **microseconds per record, not MB/s**, because MB/s follows
record size while the kernels' per-byte cost does not; the budgets sit ~2.5x
above the current measurement so host noise cannot trip them but a lost hoist
or a reintroduced per-cell allocation fails loudly. This is a throughput
instrument: it says nothing about model quality, and `bpb` is not printed.

Reference numbers (2 vCPU sandbox). The learned next-byte table is on by
default, so these are CURRENT numbers; the "before" column is the same harness
with the table disabled by reverting `noema_pretrain.lir`.

| shape | before MB/s | after MB/s | after us/rec |
|---|---:|---:|---:|
| `SYNTH_64K` | 104 | 65 | 1032 |
| `SYNTH_1M` | 1608 | 175 | 6679 |
| `SYNTH_1M_MC4` | 1129 | 165 | 7605 |
| `SYNTH_W512` | 479 | 148 | 7929 |
| `SYNTH_W2048` | 140 | 75 | 15908 |
| `REAL_CORPUS` | 14.8 | 6.8-7.4 | 1260 |
| `SCALE_16X` | 14.9 | 11.1 | 914 |

Every shape still clears 1 MB/s on native, VM and C. The cost is the predictor:
16 independent count updates per record byte into a 64 MiB table. Small records
pay the most per byte (the table walk is per corpus byte, and a 9 kB record
touches 9 k rows), which is why `REAL_CORPUS` drops from 15 to ~7 MB/s while
`SCALE_16X` (many records, larger amortisation) holds 11 MB/s.

`ai/train_turkish_corpus.lir` end to end, compiled with `-O2`: **306-376 ms**
(three runs) for 581 kB — it was 47-49 ms before the predictor landed. This
workload is ~13,800 short records, i.e. the worst case for a per-corpus-byte
table walk, so the small-corpus CLI is where the predictor costs the most. The
`.nbin` path with fewer/larger records keeps 11-12 MB/s.

## `pretrain_quality.lir` — held-out quality, same corpus, same run

Measures what the trained state actually predicts, on text it never trains on.

```sh
./zig-out/bin/lir build ai/perf/pretrain_quality.lir -O2 -o /tmp/pq
/tmp/pq /tmp/corpus100/train.tr.txt /tmp/corpus100/test.tr.txt
```

### Measured (90 MB train / 193 kB test, paragraph-disjoint split, 2-core sandbox)

| probe | value | reference |
|---|---:|---:|
| `PQ_NEXT_BYTE_BPB` | **2.620** | uniform bytes 8.00, char unigram 5.40 |
| `PQ_NEXT_BYTE_TOP1` | **53.6%** | random 0.4% |
| `PQ_TRAIN_BPB` (same measure on teaching text) | 2.059 | - |
| `PQ_MEM_RETRIEVE` | 391 / 400 held-out lines | - |
| `PQ_MEM_EXACT` | 4 / 400 | - |
| `PQ_MEM_CONTINUE` | 26 / 200 teaching lines | - |

The next-byte distribution comes from the model's own learned statistics
(`noema_pretrain_next_byte_prob`), which are written during training inside
`np_memory_add` and travel in the checkpoint (v5), so these numbers are
properties of a trained artifact, not of the harness.

Two caveats stated up front: `PQ_MEM_EXACT` is near zero *by construction* —
memory only stores verbatim lines once its 16,384 slots fill, and a 90 MB corpus
exhausts them long before the end, so held-out lines are mostly not in memory.
And nothing here is compared against another architecture's published bpb: a
comparison is only honest if the baseline is trained under identical conditions,
which this project has not done.

## `probe_scaling.lir`

How throughput scales with record size and model shape, plus the thread-overhead
measurement behind the "stays single-threaded" decision.

## Record-size ceiling

`pretrain_100mb.lir <corpus> 1048576 1` (merged, 1 MiB records) is the ceiling of
the record path: see docs/NOEMA-PRETRAINING.md, "Throughput work".
