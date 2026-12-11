# NOEMA-Phi pretraining path

See [`NOEMA-ARCHITECTURE-STATUS.md`](NOEMA-ARCHITECTURE-STATUS.md) for a
requirement-by-requirement conformance audit and the distinction between
implemented behavior and the v3.0 target.

The active training entrypoints now use `ai/src/noema_pretrain.lir`. This is a
separate raw-byte field-dynamics path: it does not import `noema_lm.lir`,
`noema_tensor.lir`, the text encoder, or the supervised fit/decoder modules.
The former LM demo and chat filenames remain as compatibility paths but now
exercise only the NOEMA-Phi pretraining API. The Transformer LM module has been
removed; test 44 now verifies the architectural replacement instead.

## Run

```sh
./zig-out/bin/lir run ai/train_text_example.lir --backend=native
./zig-out/bin/lir run ai/train_turkish_corpus.lir --backend=native
node ai/noema-training/train_synthetic_auto.mjs
./zig-out/bin/lir run ai/train_noema_lm_demo.lir --backend=native
```

`ai/chat_noema_lm.lir` no longer loads the old autoregressive model. It accepts
one raw message from stdin and reports pretraining telemetry; it intentionally
does not claim to generate a response.

## Runtime model

- The arena is allocated at runtime and exposed through an opaque `*f64` API.
  Per-document signature/card-selection scratch is reserved inside the arena, so
  document training and inference do not allocate those temporary arrays on the
  heap. The record reader still allocates bounded staging buffers. Documents
  arrive as `(raw_bytes, length, reset_kind)`. The authoring corpus is
  plain UTF-8 text; `<veriayrimi>` separates topics (standalone line or inline).
  The delimiter is framing only and is not passed into the model; all other
  topic bytes are preserved. Each topic is currently packed as a full-reset
  text-domain record, with no tokenization or JSON parsing.
- The record reader/writer implements the pretraining `.nbin` record layout:
  little-endian `u64` byte length, `u8` reset kind (`0` full, `1` partial),
  `u8` domain, then the exact byte payload. Both fixed-budget
  `noema_pretrain_nbin_train` and adaptive `noema_pretrain_nbin_train_auto`
  alternate two payload buffers; `noema_pretrain_nbin_write` emits records.
- A bounded O(1)-state harmonic recurrence computes the four sampled Fourier
  signature pairs without per-byte trig calls (at most 8,192 evenly spaced byte
  samples). Test 54 compares it with direct Fourier sums. This is still not the
  architecture's damped sliding-window Goertzel. The cavity selector routes
  these signatures through the binary max-norm atlas and returns four exact
  top-K resonance cards; the current training entrypoint rebuilds bounds for
  each selection, so total work remains O(C·D), not strict O(log C). Eight
  streams are integrated per active cavity. Every eighth document receives a paired deterministic
  counterfactual branch; that branch reverses the encoded phase variable across
  its field input (it is not stochastic additive noise).
- Partial reset clears working fields but preserves the causal context and
  perturbation ring; full reset also clears that context. The spectral active
  band advances 25%, 50%, 75%, then 100% only after at least eight records in
  the current phase and eight consecutive records with relative energy change
  below 0.5%. This is an operational plateau proxy, not the architecture's
  full moving-average free-energy scheduler.
- Field evolution now uses a nonlinear radial half-kick, the analytic linear
  ETD mode, and a second nonlinear half-kick at coarse `0.30`/fine `0.15` step
  sizes. The linear coefficients match the damped oscillator energy used by
  `np_energy`; curriculum cutoff and the early-stability check remain active.
  This is not the full spatial Randers PDE, DCT Strang scheduler or protection
  propagator. A 16-pulse consolidation interval updates bounded cavity-local
  parameters. Consolidation is gated by energy surprise; the perturbation branch
  stores a margin diagnostic, but CAWR and the architecture's complete loss are
  not implemented.
- Automatic `.nbin` training plans per-record macro steps from curriculum
  stage, payload length, prior surprise gate, plateau and early-exit telemetry,
  subject to a caller cap (the current trainer uses 4). A prior numerical failure
  blocks further automatic steps. The run records selected/mean macro budgets;
  `RECORDS` and `RECORD_BYTES` scale the synthetic corpus; the default is 4,096
  records, with no hard-coded record ceiling. Host address space, RAM and disk
  are the practical limits. The Node promotion pipeline preflights disk capacity,
  checks the complete manifest, trained-record totals, exemplar presence, macro
  telemetry, task-family coverage and exact-record probes, then requires
  abstention on five out-of-domain probes before publishing. It validates a
  private staged checkpoint without switching the live alias; rollback preserves
  the previous alias on publication failure. These probes are safety and corpus
  retrieval checks, not held-out language-quality or reasoning evidence.
- Each successful training record additionally contributes at most one
  deterministic first eligible complete source line (maximum 256 bytes) to an
  in-state exemplar ring sized to the planned record count. This aligns generated
  validation examples with stored anchors and avoids selecting from whitespace
  padding tails. The training entrypoints size capacity from the planned record
  count; the state can be expanded beyond its initial 256 slots. A full state now
  rejects the next document without evicting existing exemplars; callers expand
  it with `noema_pretrain_expand_memory` and retry. There is no configured maximum
  slot count, though host memory, disk, address space and integer representation
  remain finite. The 256-byte exemplar-line limit is still in force.
  Inference first prefers an exact byte-substring match for sufficiently long
  prompts, then falls back to a normalized 512-feature byte-5-gram score with the
  requested `0.22` threshold plus at least one case-insensitive whole-token
  overlap with the candidate. The token guard prevents unrelated hash-bucket
  collisions from passing solely on a low score; both checks remain lexical,
  heuristic, and non-semantic. Matching returns stored lines, not newly generated
  calculations or prose.
  Checkpoint v4 stores its memory capacity in the payload size and verifies it
  with the checksum; v1-v3 checkpoints remain loadable. The chat UI labels matches and abstentions.

## Tests

The authoring corpus is `ai/noema-training/pretrain_corpus.tr.txt`, with a
`<veriayrimi>` delimiter between topics. `ai/train_turkish_corpus.lir` converts
each topic to a full-reset text-domain `.nbin` record and trains on those
records. `ai/tests/48_noema_pretrain_plaintext.lir` checks the topic framing on
native, VM, and C backends. `ai/tests/46_noema_pretrain.lir` checks the arena
API, sparse activation, eight streams, and document schedule;
`47_noema_pretrain_nbin` checks binary writing/loading and alternating buffers.
`49_noema_pretrain_learning` verifies deterministic phase reversal on the paired
branch; tests 50 and 51 verify surprise-gated updates and plateau-triggered
curriculum transitions; test 52 verifies the two reset scopes; test 53 verifies
checkpoint v4 round-trip, v1-v3 compatibility and checksum rejection; test 54 checks
harmonic-spectrum equivalence with direct Fourier sums; test 55 checks numerical
rejection and checkpoint preservation. Test 56 uses two training lines and a
separate paraphrased query to check corpus-derived retrieval, unrelated-query
abstention, and persistence through checkpoint save/load. Test 57 checks that a
full memory refuses insertion without eviction, allows a record with no eligible
short anchor to train, then expands past 256 slots, retains the earliest
exemplar and persists all 300 slots in a v4 checkpoint.
Tests 58-61 verify the geometry,
implicit-midpoint wave, analytic ETD, and binary atlas kernels; test 62 checks
the adaptive macro planner, auto `.nbin` path, requested 0.22 retrieval
threshold and exact-substring retrieval. The connected pretraining
path remains covered by tests 46-57. All these tests target native, VM, and C;
test 53 uses `-O1` due a current LIR `-O2` checkpoint-test codegen issue. The
`.nps` v4 state snapshot uses a 32-bit FNV-1a payload
check and retains v1-v3 read compatibility; the chat server fsyncs the temporary file and
model directory around the versioned rename. This is not the specified `.nphi`
Parseval/DCT container or a full crash-resume protocol.

## Large local corpus run (2026-11-24)

`build_large_pretrain_corpus.py` assembled local LIR documentation and source
files into 70 plain-text topics. Each run consumed **566,714 payload bytes**
(about 0.541 MiB; 566,990 source bytes including 276 delimiter-line bytes) in
70 full-reset records. On the sandbox x86_64 Xeon 2.60 GHz host, three
end-to-end native `lir run` timings (process/compile startup included) after
the gated-learning, reset-scope, checkpoint-integrity, byte-preserving parser,
harmonic-recurrence and numerical-guard changes were 0.846, 0.741, and 0.756
seconds; median **0.756 seconds** (about 0.715 MiB/s). Each pass scheduled 8 do-perturbation documents and
remained at spectral stage 0 because the measured records did not satisfy the
plateau criterion. This is a local technical corpus, not a large general-language
dataset or a quality benchmark. A separate HTTP stress test used a synthetic
66,000,066-byte repeated-byte body, packed into 63 records; three end-to-end
runs took 1.046, 1.052, and 1.145 seconds (median 1.052 s; accept median
0.237 s, training median 0.815 s). This is only an upload/throughput test, not
an intelligence benchmark. The trainer writes a flat
`.nps` snapshot, but there is no `.nphi` artifact or complete crash-resume
protocol. The expanded 4,096-record synthetic training run (16 arithmetic and
unit-conversion families) is summarized in [`../noema-training/PRETRAINING-RUN.md`](../noema-training/PRETRAINING-RUN.md); it is a full corpus ingestion/retrieval run, not evidence of general language learning.

## Throughput work (2026-12-10): where the bytes/second go

The path was profiled per stage before anything was changed
(`ai/perf/pretrain_throughput.lir` is the permanent instrument; the throwaway
stage timers are gone). At the authoring-corpus shape (64 cards, `d=8`,
`n=128`, ~8 KiB records, adaptive macro mean 1.96) one record cost ~1.33 ms.

The profile was not where the source code suggests. Measured per call at that
shape (before / after):

| stage | before | after | why |
|---|---:|---:|---|
| `noema_pretrain_reset` | 1227 us | 20 us | cleared a 1 MiB field with a **scalar store loop** (61x) |
| early-exit velocity scan (inside the macro loop) | 574 us | 50 us | same scalar-store loop + per-access index helper (11x) |
| `np_inject` | 290 us | 116 us | per-cell helper calls, per-lane byte reads (2.5x) |
| `np_step` (one call) | 411 us | 21 us | ETD coefficients rebuilt per cell (20x) |
| `np_energy` | 233 us | 30 us | hoisted bases, four lanes (7.8x) |
| `np_signature` | 184 us | 12 us | 12-byte sample groups, four lanes |
| `np_select` | 21 us | 18 us | five `@malloc`s per record removed |

Four changes carried most of it:

- **Bulk clears.** The field working set is `8*K*B*N*NT` f64 (~1 MiB at the
  default shape) and is recomputed from scratch for every record. A scalar
  store loop moved that at ~130 MB/s; `@memset` lowers to `rep stosb` and the
  arena blocks are 16-f64 aligned, so the reset drops from 1227 us to 20 us.
  **This single change is most of the end-to-end win** — the kernels were never
  the bottleneck at small records.
- **Per-lane vectorization.** The complex field is four f64 per cell; the
  kernels walk `NP_NT` (=4) neighbouring cells as one tile of four independent
  FLOP chains (`np_inject`, `np_energy`, `np_step`, `np_velocity`,
  `np_signature`). LIR's native backend has no FP register allocator (E2E report
  §10: 164 `movq` round trips per loop body) and does not auto-vectorize
  (measured), so independent scalar chains are the only source of
  instruction-level parallelism. `np_at()` is now the tile address
  `((slot*NP_B+stream)*N+cell)*4`, so every existing `np_at`/`np_array` access —
  tests and checkpoints — addresses exactly the byte the kernels write.
- **Hoisted invariants.** `np_array`, `np_orta`, `np_at` are non-inlined
  helpers and were re-derived per cell; the per-card chart was rebuilt for every
  cell although it is identical for all cells of a card. Both are now loop
  invariants. This is the §10 addressing lesson applied to the field kernels and
  it is the second largest win after the clears.
- **ETD coefficients cached.** The analytic propagator matrix depends only on
  `kappa(i)` and `dt`; it was rebuilt (three branch regimes, up to three
  `np_exp` calls per cell) on every `np_step`. It is now built once per `(N,dt)`
  into an arena-resident table (`NP_DT_TABLE` slots) and applied inline.
  `np_etd_coeffs` mirrors `noema_phi_etd_step` branch for branch; the scalar
  function remains the reference and keeps its own tests.

Also: selector scratch (signatures/bounds/meta/scores/stack) moved from five
`@malloc` calls per record into the arena, the arena blocks are 16-f64 aligned,
and the lexer token capacity rose from 16384 to 65536 (`lex.MAX_TOKENS`, per
compilation unit) because the field kernels no longer fit; the overflow path now
reports a capacity error instead of a bogus "invalid character".

The one deliberate numerics change is `np_signature`'s sampling: 12-byte groups
instead of one byte out of `ceil(len/8192)`. It is still a bounded sampled
Fourier projection and still agrees with a direct sum of the same samples to
1e-9 (test 54), and it is 12x less preprocessing per record. Everything else is
bit-identical, and tests 44, 46-57, 62 and 63 pass on native, VM and C.

### Measured result

`ai/perf/pretrain_throughput.lir`, native backend (VM and C in
`ai/perf/README.md`):

| shape | before | after | x |
|---|---:|---:|---:|
| 64 KiB records, default model | 8.65 MB/s | 104 MB/s | 12x |
| 1 MiB records, default model | 146.8 MB/s | 1608 MB/s | 11x |
| 1 MiB records, macro cap 4 (trainer default) | 93.9 MB/s | 1129 MB/s | 12x |
| 1 MiB records, `n=512` (256 cards, `d=16`) | 31.9 MB/s | 479 MB/s | 15x |
| 1 MiB records, `n=2048` (1024 cards, `d=32`) | 5.9 MB/s | 140 MB/s | 24x |
| committed authoring corpus, end to end | 1.09 MB/s | 14.8 MB/s | 14x |
| 16x that corpus (9.3 MB of records) | - | 14.9 MB/s (0.63 s) | - |

Every shape, on every backend, is now above 1 MB/s. The committed corpus goes
through the real packer and the real auto-macro trainer, not a kernel loop:
`ai/train_turkish_corpus.lir` compiled with `-O2` trains its 581,042 bytes in
**47-49 ms** wall (median of three runs), against 304 ms before — 12.1 MB/s
including process startup.

The gate is executable: `ai/perf/pretrain_throughput.lir` prints
`PT_<LABEL>_US_REC` plus `PT_<LABEL>_GATE` (1/0) against a per-shape budget ~2.5x
above the measurement, and exits 1 if a shape regresses past it. The gate is on
microseconds per record, not MB/s, because MB/s follows record size while the
kernel's per-byte cost does not. `ai/perf/README.md` documents every key.

### 100 MB of real corpus, end to end (2026-12-10)

`ai/perf/pretrain_100mb.lir` reads a plain-text corpus of any size, packs it
into `.nbin` records on disk and trains every record through the real
auto-macro trainer. Corpus for this run: 100,008,402 bytes of real prose and
source assembled from this repository's own documentation, source and docs
(7,378 distinct paragraphs, repeated to reach the size — a throughput
measurement, not a quality one), framed into 10,835 `<veriayrimi>`-delimited
records of ~9.2 kB. Three runs, 2-core sandbox, native backend:

| | seconds | MB/s | MB/minute |
|---|---:|---:|---:|
| pack (read + frame 100 MB) | 0.45-0.60 | 167-222 | 10,000-13,200 |
| train (10,835 records, macro mean 2.0) | 6.28-6.66 | **15.3** | **920** (median 924) |
| end to end | 6.9-7.2 | 14.1 | 826-868 |

Peak RSS **46 MB**, independent of corpus size (the corpus streams; only the
current record and the model state are resident). The 100 MB corpus therefore
trains in ~6.5 s per pass, i.e. **~924 MB per minute** of real training data.

The same bytes at other framings, through the same kernels:

| framing | records | MB/s | MB/minute |
|---|---:|---:|---:|
| `<veriayrimi>` topics, ~9.2 kB (default) | 10,835 | 15.3 | 920 |
| merged, 64 KiB records | 1,529 | 89.5 | 5,400 |
| merged, 1 MiB records | 96 | 971 | 55,000 |

This is the mechanism behind the number: `noema_pretrain_document` runs the
field update over the model's N cells once per record, so a record costs
~600 us *regardless of how many bytes it carries*. At 9.2 kB per record that is
15 MB/s; the same 600 us amortized over 1 MiB is ~1 GB/s. Record framing, not
the kernels, sets small-record throughput — which is why the trainer's own
framing (delimiter-delimited topics) is the honest default and why merging is
offered as an explicit, documented knob rather than a silent change to what a
record means.

### What 1 MB/s needs

1 MB/s = 1 MB of trained corpus bytes per wall second. That is met with 9-1600x
headroom depending on record granularity, so the remaining constraint is record
size and model width, not the field update:

- **Record size is the lever.** Same model, same work per byte: ~9 kB records
  reach 15 MB/s because per-record work (arena reset, selector, ETD table)
  still dominates; merged 1 MiB records reach 971 MB/s. Note that the trainer's
  default framing does *not* merge: `noema_pretrain_pack_topics` splits on
  `<veriayrimi>` and one delimiter topic is one record, deliberately, because a
  record is the unit of the reset and of the steering signal. Merging is a
  documented knob (`pretrain_100mb.lir ... 1048576 1`), not a speedup the trainer
  silently applies, and it changes what a record means.
- **Model width costs per byte.** `n=512` is 3.4x slower per byte than `n=128`
  and `n=2048` another 3.4x, because the field update is `O(N)` per record.
  Above `n=512` the honest fix is fewer macro steps per record
  (`noema_pretrain_auto_macros_suggest` already adapts 1..4), not a bigger
  arena.
- **Threads are not free here.** A spawned worker costs ~30-50 us to create and
  `@thread_join` itself takes ~9.9-11.7 ms on this 2-core sandbox
  (`ai/perf/probe_scaling.lir` prints both, three runs). A field tile is ~1-2 us,
  so any split joined per tile pays three orders of magnitude more than the
  tile. The parallel v3 path (`ai/src/noema_v3/noema_v3_scale_mt.lir`) pays the
  same join once per shard and measures only 1.18x, which is why the field
  trainer stays single-threaded: measured, not omitted.

## Learned next-byte statistics: quality without giving up throughput (2026-12-10)

Throughput was measured first, so "add quality" had a budget: whatever is added
runs per byte of every record and must leave the path far above 1 MB/s.

### What was added

The trainer now learns a **byte-level predictive distribution inside the same
pass** that updates the field: for every byte of every record, the 4-byte context
that precedes it is hashed into a count table and the following byte's count is
incremented. The table is part of the model state (checkpoint **v5**; v4 and
older still load), it is written by `np_nb_learn` from `np_memory_add`, and
`noema_pretrain_next_byte_prob` / `_predict_byte` / `_next_byte_counts` read it
back, so held-out quality is a property of a trained artifact rather than of an
evaluation script. It is character-level statistics over raw corpus bytes — no
tokenizer, no vocabulary, no model parameters.

### Sizing is measured, not chosen

Held-out bpb and the cost of learning it, over a 90 MB / 193 kB paragraph-disjoint
split of real repository text:

| buckets | table | bpb | top-1 | ns/byte |
|---:|---:|---:|---:|---:|
| 2^14 | 17 MB | 3.18 | 0.657 | - |
| 2^16 | 67 MB | 2.62 | 0.743 | ~12 |
| 2^17 | 134 MB | 2.41 | 0.769 | - |
| 2^18 | 268 MB | 2.25 | 0.786 | 12 |

2^18 is 8% better and 4x the memory — and it exceeds the VM backend's 256 MiB
per-allocation limit, which is a real constraint, not a preference. 2^16 was
chosen: it keeps 67% of the quality gain, keeps the state inside one 256 MiB
allocation on every backend, and costs 12 ns/byte, i.e. 10% of the pipeline.
Longer contexts do **not** help at fixed memory (5 bytes -> 2.59, 6 -> 3.12,
8 -> 4.14 bpb): they fragment the table, so the context is 4 bytes.

### Measured result

| | before | after |
|---|---:|---:|
| held-out next-byte bpb | (no predictor existed) | **2.620** |
| held-out next-byte top-1 | - | **53.6%** |
| uniform-byte floor / char unigram | 8.00 / 5.40 bpb | same measure |
| teaching-text bpb (same harness) | - | 2.059 |
| 100 MB corpus throughput | 13.3 MB/s (800 MB/min) | **12.0 MB/s (721 MB/min)** |
| end to end (pack + train) | 14.1 MB/s | 11.4 MB/s (682 MB/min) |
| small-corpus CLI (`train_turkish_corpus.lir`, 13.8k tiny records) | 47-49 ms | 306-376 ms |
| synthetic gate shapes (`pretrain_throughput.lir`) | 104-1608 MB/s | 65-175 MB/s |
| checkpoint size | 48 MB | 116 MB |

The path stays **12x above the 1 MB/s target** with the predictor on.

### What this is not

It is **not** evidence that this model beats an LMM, Mamba or NCM. Those are
trained baselines; this is a raw-byte field trainer with character statistics.
Nothing here is compared against a published number from another architecture,
because such a comparison is only meaningful when both are trained under the same
data, budget and evaluation, and that has not been done. The honest claims are:
(a) the model now produces a calibrated distribution over the next byte and beats
the uniform and unigram floors by 3.1x and 2.1x respectively on data it has never
seen, (b) that capability is inside the checkpoint, and (c) it costs 10% of a
throughput budget that had 13x of headroom.

### A measurement bug worth recording

The first version of the harness passed the *target* byte's address as the
context and reported 11.5 bpb (worse than uniform). It was not the model: the API
takes a pointer to the start of the 4-byte context, and scoring the context that
*follows* the truth measures nothing. This is the same class of mistake as a
timing loop whose result is not consumed: it looked like a result. The fixed
harness reports 2.62 bpb and the same table served both readings.

## 8 GB pretraining run + real inference from the reloaded checkpoint (2026-12-10)

Third scale step, and the first one that trains over gigabytes and then *uses*
the artifact: `ai/perf/pretrain_9gb.lir` streams the corpus (framing and training
are fused because a 9 GB corpus plus a 9 GB `.nbin` does not fit on this disk),
trains every record through the real `np_auto_macros` + `noema_pretrain_document`
path, saves the flat `.nps`, **reloads that file**, and then measures generation,
recall and next-byte cost from the reloaded state -- not from the in-memory copy.

Corpus: `ai/corpus_gen/build_9gb_corpus.py` builds it from this repo's own text
(7,058 unique prose/code blocks, ~3.9 MB) by deterministic lexical rotation plus
generated sentences from a 4,000-word pool: **9,000,014,029 B**, split
8,100,004,097 train / 450,003,488 dev / 450,006,444 test at block level.
`ai/corpus_gen/verify_split.py` checks the manifest (0 blocks in more than one
split) and compares dev/test 40-byte windows against a **train-internal**
baseline: dev 13.57 %, test 10.85 % vs baseline 54.82 % -> `SPLIT_CLEAN=1`. The
first version split by output position, put rotated copies of the same block in
different splits, and measured 47.9 / 49.1 % -- rejected.

| measured | value |
|---|---:|
| source bytes / trained bytes | 8,100,004,097 / 8,087,397,425 (99.8 %) |
| records trained | 969,744 |
| train time (document calls only) | 673.1 s = 0.187 h |
| throughput | **12.01 MB/s = 720.9 MB/min** |
| wall (incl. stream, save, reload, inference) | 779.3 s |
| hours per GB trained | 0.0231 |
| checkpoint | 639,943,664 B, reload 1.79 s |
| exemplar memory | 131,072 slots full; 3 growths; 818,864 records trained after it filled |
| held-out next-byte bpb | **2.797** (uniform 8.00, char unigram 5.381) |
| held-out next-byte top-1 | **52.99 %** |
| generation, 8 held-out prompts | 8/8 produced 128 bytes (1024 B total) |
| teaching-line recall | 3/20 exact, mean match 0.745 |
| held-out lines | 1/20 abstained, mean match 0.465 |

Exemplar memory vs corpus size is the real ceiling here: one slot holds one
teaching LINE (<=256 B) and a record contributes at most one, so all 969,744
records would need ~970k slots (~3.9 GB of state) against 3.9 GB of host RAM. The
harness grows to a documented cap (131,072 slots, ~570 MB of state) and then calls
`noema_pretrain_document_saturated`, which trains the record -- field update and
learned next-byte statistics included -- while skipping the exemplar insert. The
strict entry point still refuses such a record with `0-2.0` and evicts nothing;
saturation is a per-call decision by the caller, never implicit. Test 71 covers
both behaviours and the checkpoint round trip.

Honest reading of the numbers: held-out bpb at 8.09 GB (2.797) is *not* better
than at 100 MB (2.620) or 200 MB (2.655), and it should not be -- the corpus is a
rotation expansion of the same ~4 MB of source text, so bytes 4-8 billion add no
new information, only repetition. What the 8 GB run establishes is the mechanical
result the question asked for: the real trainer runs for 8.09 GB at 721 MB/min,
leaves a 640 MB artifact, and that artifact generates and scores when reloaded.
"More corpus" is not the lever for quality here; a corpus with new content, and a
larger next-byte table (the 2^18 row measurement: 2.25 bpb at 200 MB, 8 % better
but 4x the memory and above the VM's 256 MiB allocation limit), are.

## Kalite turu (2026-12-10): iki tablolu predictor + dev'de seçilen karışım

Amaç, held-out kaliteyi artırırken hızı korumak. Ölçülen durum: tahminci
kalitenin tek taşıyıcısı, ve ölçek ölü (8,09 GB -> 2,797 bpb; 200 MB -> 2,655;
100 MB -> 2,620 — korpus aynı ~4 MB metnin rotasyonu, bayt eklemek bilgi
eklemiyor).

### Ne değişti

1. **İkincil 6-bayt tablosu** (2^16 satır). 6-bayt bağlam tek başına sabit
   bellekte *daha kötüydü* (3,12 vs 2,62): tabloyu parçalıyor. Birincil 4-bayt
   tablosuna **backoff** olarak karıştırıldığında ise tam olarak birincilin
   belirsiz olduğu yerde çözünürlük ekliyor.
2. **Birincil tablo 2^16 -> 2^17.** 2^18 denendi ve native'de çalışıyor, ama
   VM backend'inin **ölçülen** tek-tahsis sınırı 256 MiB (268 MB): 2^18+2^16 =
   337 MB trap ediyor. 2^17+2^16 = 202 MB tablo, toplam durum 275 MB, üç
   backend'de de çalışıyor.
3. **Karışım ağırlığı durumda** (`NP_NB_LAMBDA`) ve **dev split'inde** seçiliyor
   (0..1 arası 9 adım); test split'i yalnızca nihai rapor için kullanılıyor.

### Ölçülen sonuç

**Küçük ölçek (30 MB eğitim, aynı harness, aynı split):**

| ölçüm | önce (4-bayt 2^16) | şimdi (2^17 + 2^16, w=0,125) |
|---|---:|---:|
| dev bpb | 2,695 | **2,492** (−7,5 %) |
| test bpb | 2,668 | **2,456** (−8,0 %) |
| test top-1 | %53,0 | **%57,4** |
| hız | 596 MB/min | 562 MB/min (−5,7 %) |
| durum | 140 MB | 275 MB |

**Tam ölçek (8.100.004.097 B eğitim, 969.744 kayıt):**

İki yapı da **aynı harness, aynı korpus, aynı 969.744 kayıt** ile ölçüldü
(tek fark tahminci), yani fark mekanizmaya ait, korpusa değil:

| ölçüm | önce (4-bayt 2^16) | şimdi (2^17 + 2^16) |
|---|---:|---:|
| test bpb | 2,851 | **2,464** (−%13,6) |
| test top-1 | %53,29 | **%57,34** |
| dev bpb (yalnız yeni yapı; ağırlık burada seçiliyor) | — | 2,524 |
| hız | 622,8 MB/min | 536,2 MB/min (−%13,9) |
| eğitim süresi | 0,216 h | 0,251 h |
| durum / tahsis | 640 MB | 774,7 MB (tek arena) |
| geri yükleme | 1,79 s | 0,98 s |

Hız kaybı, öğrenme döngüsünün **her bayt için iki tabloya** yazmasından
(2^17'de daha çok cache miss). 536 MB/min hâlâ 1 MB/s hedefinin 536 katı, yani
takas bilinçli: kalite %13,6 iyileşti, hız hedefin çok üstünde kaldı.

Ablasyon (aynı koşu, dev split'i): yalnız birincil 4-bayt tablo **2,683** ·
yalnız 6-bayt backoff **3,742** · karışım **2,524**. Yani kazanç "daha büyük
tablo"dan çok **karışımdan** geliyor: backoff tek başına birincilden kötü,
birincille karışınca en iyi. Ağırlık her iki koşuda da dev'de 0,125 seçildi.

### Bu turda bulunan iki gerçek hata

- **Finiteness/checksum taraması yanlış kapsamdaydı.** `save` tüm arenayı
  (`floats` kadar) f64 olarak gezip `np_finite` soruyordu; 202 MB'lık sayım
  tablosu yoğun u32 veri, sonunun dolgu baytları geçerli bir f64 değil. Artık
  yalnızca model yarısı (`np_nb_off(st)` öncesi) kontrol ediliyor.
- **`np_nb_off` bayt cinsinden bir offset.** Yeni finiteness taramasını
  "float sayısı" sanıp doğrudan kullandım; 572 milyon "float" okuyup arenanın
  dışına çıktı ve `save` bir `ud2` ile öldü. Doğrusu `np_nb_off(st)/8`. Bu, aynı
  hatanın iki kez (önce yanlış kapsam, sonra yanlış birim) yapıldığı bir yerdi.
- **Checksum bayt-bayt FNV-1a'ydı.** 275 MB'lık artefaktta bu, VM'de tek başına
  komut bütçesini tüketiyordu. 8-bayt kelime bazlı 64-bit FNV-1a'ya geçildi ve
  checkpoint sürümü **v6** oldu. v5 dosyaları (eski 2^16 tablo) artık
  yüklenmiyor — yeni arenaya yerleştirilemezler — ve bu açıkça reddediliyor.
