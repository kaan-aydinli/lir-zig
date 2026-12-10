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

Reference numbers (2 vCPU sandbox, 2026-12-10):

| shape | native MB/s | native us/rec | vm MB/s | c MB/s |
|---|---:|---:|---:|---:|
| `SYNTH_64K` | 104 | 627 | 93 | 87 |
| `SYNTH_1M` | 1608 | 652 | 1388 | 1230 |
| `SYNTH_1M_MC4` | 1129 | 929 | 865 | 1181 |
| `SYNTH_W512` | 479 | 2185 | 387 | 301 |
| `SYNTH_W2048` | 140 | 7494 | 91 | 94 |
| `REAL_CORPUS` | 14.8 | 545 | 9.6 | 10.9 |
| `SCALE_16X` | 14.9 | 540 | 10.4 | 9.9 |

Every shape clears 1 MB/s on all three backends. `SCALE_16X` is 9.3 MB of
records in 0.63 s on native.

`ai/train_turkish_corpus.lir` end to end, compiled with `-O2`: **47-49 ms**
(median 48 ms, three runs) for 581,042 bytes — 12.1 MB/s of wall-clock training
including process startup; it was 304 ms before the throughput work.

## `pretrain_100mb.lir` — full real-corpus run at 100 MB

Reads a plain-text corpus of any size, packs it into `.nbin` records on disk,
then trains every record through the real auto-macro trainer. The corpus is not
shipped; pass the path.

```sh
./zig-out/bin/lir build ai/perf/pretrain_100mb.lir -O2 -o /tmp/p100
/tmp/p100 /path/to/corpus.tr.txt [max_topic_bytes] [merge]
```

`merge=1` ignores `<veriayrimi>` boundaries and packs purely by size, which
isolates the per-record cost of the field update.

### Measured: 100,008,402 bytes (95.4 MiB), 10,835 records, 2-core sandbox

| record framing | records | train seconds | MB/s | **MB/minute** |
|---|---:|---:|---:|---:|
| delimiter topics (~9.2 kB), default | 10,835 | 6.36-6.61 | **15.2** | **908-942** (median 924) |
| merged, 64 KiB records | 1,529 | 1.09-1.14 | 89.5 | ~5,400 |
| merged, 1 MiB records | 96 | 0.106-0.113 | 971 | ~55,000 |

Pack (read + frame 100 MB) costs 0.45-0.6 s, so end to end the default framing
is ~850 MB of corpus per minute. Peak RSS 46 MB, independent of corpus size
(the corpus streams; only one record and the model state are resident). The run
also saves the trained state (`/tmp/pretrain_100mb.nps`, 48,339,336 bytes) so
the artifact a real run produces is checked too, not just the timing.

The three rows are the same bytes through the same kernels. The field update
runs over the model's N cells once per record, so one record costs ~600 us no
matter how much text it holds: at 9.2 kB records, ~600 us/record is 15 MB/s; at
1 MiB records the same ~600 us covers 1 MiB. **Record framing, not the kernels,
is what sets MB/s on small-record corpora.**

## `probe_big_records.lir`

Per-byte cost with almost no per-record overhead: 64 records of 1 MiB. This is
the ceiling of the record path, and the reason record size is the first lever
(docs/NOEMA-PRETRAINING.md, "Throughput work").
