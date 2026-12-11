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

## `pretrain_9gb.lir` — gigabytes of real training, then real inference

```sh
./zig-out/bin/lir build ai/perf/pretrain_9gb.lir -O2 -o /tmp/p9
/tmp/p9 <train.tr.txt> <dev.tr.txt> <test.tr.txt> [max_topic=9000] [mem_cap_slots=131072]
```

The dev split is not decoration: the 4-byte/6-byte mixture weight is swept
there (nine values), so the reported test numbers never choose a
hyper-parameter. The harness also prints the ablation (primary only, backoff
only, mixture) on dev, and the real arena size (`P9_ALLOC_BYTES`).

Streams the corpus, frames it into records and trains each one through the real
auto-macro trainer (packing and training are fused: two 9 GB copies do not fit on
this disk), saves `/tmp/pretrain_9gb.nps`, **reloads that file** and runs:

| key | meaning |
| --- | --- |
| `P9_TRAIN_BYTES`, `P9_COVERAGE_PERMILLE` | bytes the trainer actually consumed |
| `P9_TRAIN_MB_PER_MIN`, `P9_HOURS_PER_GB`, `P9_TRAIN_HOURS` | measured throughput |
| `P9_STATE_BYTES`, `P9_LOAD_SECONDS` | artifact size and reload cost |
| `P9_SATURATED_RECORDS` | records trained after exemplar memory reached the cap |
| `P9_PROMPT=`, `P9_GEN=` | held-out prompt and the bytes the reloaded model generated |
| `P9_TEACH_EXACT_RECALL`, `P9_HELDOUT_ABSTAIN` | recall on stored lines vs abstention |
| `P9_DEV_BPB` (x9), `P9_CHOSEN_WEIGHT` | the dev sweep and the weight it picked |
| `P9_DEV_PRIMARY_ONLY_BPB`, `P9_DEV_BACKOFF_ONLY_BPB` | the ablation, on dev |
| `P9_ALLOC_BYTES` | real arena size (VM backend refuses >256 MiB in one alloc) |
| `P9_NEXT_BYTE_BPB`, `P9_NEXT_BYTE_TOP1`, `P9_UNIGRAM_BPB` | test-split next-byte cost |
| `P9_RESULT` | `OK` / `FAILED`; exit 1 on `FAILED` |

Measured on 8,100,004,097 B of corpus (2 vCPU, 3.9 GB host):

| | 4-byte 2^16 table (shipped) | 2^17 + 2^16 mixture (current) |
|---|---:|---:|
| records / bytes trained | 969,744 / 8,087,397,425 (99.8 %) | same |
| throughput | 622.8 MB/min | 536.2 MB/min |
| train hours | 0.216 | 0.251 |
| dev bpb | — (not reported) | 2.524 |
| test bpb / top-1 | 2.851 / 53.29 % | **2.464 / 57.34 %** |
| checkpoint | 639,943,664 B | 774,685,744 B |

Cost and quality both moved; the throughput is still 536x the 1 MB/s target, so
the trade is intentional. Full table, ablation and caveats:
`ai/docs/NOEMA-PRETRAINING.md`.

Two things this harness had to fix rather than work around:

- **Reporting shape.** The prelude's `printInt`/`printFloat` end their output
  with a newline, so chained `print("K=") printInt(v)` writes `K=` and the value
  on separate lines. Every line here is built in one buffer and written with a
  single `@write`, which also keeps a raw-byte generation transcript on one line.
- **Exemplar ceiling.** A full exemplar memory still refuses a record
  (`0-2.0`, no eviction). Past the cap the harness trains through
  `noema_pretrain_document_saturated`, which keeps the field update and the
  next-byte statistics and only skips the exemplar insert, and reports how many
  records were reached that way.
