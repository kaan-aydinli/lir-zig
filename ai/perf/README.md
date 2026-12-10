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

## `probe_big_records.lir`

Per-byte cost with almost no per-record overhead: 64 records of 1 MiB. This is
the ceiling of the record path, and the reason record size is the first lever
(docs/NOEMA-PRETRAINING.md, "Throughput work").
