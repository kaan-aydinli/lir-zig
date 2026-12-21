# KINETA-FW reference modules in Lir

Plain-Lir reference implementations of the monograph's math, at reference
scale, for the parts Lir can express exactly today: Zero-BP predictive
coding (PC + InfoPro + DHFA, including the v0.9 one-step spectral sweep and
the double-buffered async local update), ARH-DeltaProduct (`n_h = 2`,
chunkwise WY at the full `C = 128` chunk), decoupled MLA with RoPE LUT, FWHT
4-bit KV + phase-aware pruning, Monarch-2 + nGPT SLERP, Sigmoid/L1 MoE +
optional PK-VEM, Adaptive Latent Reasoning including the executed Z_16
policy benchmark, Top-8K shortlist LM head, LayerSkip shadow rollback, fused
chunked CE, 8-bit SR AdamW, VNNI `S_W[o]` compensation, KFT-BPE-64K,
Vitter-R streaming, the Radix/S_t-LRU/continuous-batching server pieces, the
`.kfw v2` header with BLAKE3 digests, the unified pretraining driver (WSD +
8-bit SR AdamW + Vitter streaming + MoE load balance + short→long curriculum
+ .kfw/.kfwo save/resume), the fair executed `%9` vs `%22` active-parameter
comparison, FP8 dual-microbatch EP dispatch, the
cluster DSMEM/L2 exchange model, the roofline/Amdahl arithmetic and the
15-gate verify runner.

`kineta/src/e2e.lir` assembles those pieces into one end-to-end model
(embedding, 3:1 ARH/MLA hybrid blocks, Monarch-2 + MoE + SLERP, packed KV
ring cache, shortlist head, Zero-BP local PC training, shadow rollback, ALR
halting and greedy generation). For long sequences the MLA cache is a
32-position sliding window with 8192-entry RoPE tables; sequences <=32 are
behavior-preserving relative to the original full cache.

    lir test kineta                      # 83 reference tests
    lir test kineta/src/e2e_tests.lir     # 46 tests, incl. the long-context ring-cache one
    lir test kineta/src/pretrain_tests.lir # 60 tests (driver/checkpoint/compare/data/io)
    lir run kineta -- verify             # 15-gate table (12 PASS, 1 SKIP, 2 PARTIAL)
    lir run kineta -- alrbench           # measured ALR policy benchmark
    lir run kineta/src/e2e_main.lir       # train + generate demo
    lir run kineta/src/pretrain_main.lir -- train 40   # WSD+AdamW+stream+resume demo
    lir run kineta/src/pretrain_main.lir -- train-file <corpus> [steps] [prefix] [lr_max] [seed]
    lir run kineta/src/pretrain_main.lir -- continue-file <corpus> <prefix> [extra_steps]
    lir run kineta/src/pretrain_main.lir -- compare    # fair %9 vs %22 harness
    lir run kineta/src/pretrain_main.lir -- data       # token-stream format demo
    lir run kineta/src/pretrain_main.lir -- file-info <path>   # raw-bytes or KTS v1
    lir run kineta/src/pretrain_main.lir -- convert <in> <out.kts>
    python3 kineta/data/make_kts.py                   # rebuild sample .kts corpora

A sample multilingual pretraining corpus and held-out validation text in
both raw UTF-8 and KTS v1 form live in `kineta/data/` (see
`kineta/data/README.md`).

The end-to-end model, the unified pretraining driver and the comparison
harness have their own entry points because the compiler's fixed AST capacity
cannot hold the whole project plus the model in one compilation. The driver
flattens the 10,944 local-PC trainable values into 171 64-value groups for one
8-bit stochastic-rounding AdamW state, resumes bit-exactly from a `.kfw v2` +
`.kfwo` checkpoint pair with BLAKE3 digests, and rejects corrupted/truncated
or mismatched checkpoints. `pretrain_io.lir` connects the codecs and
checkpoints to host files through `@open/@read/@write/@stat`, so
`-- train-file` reads raw UTF-8/text or KTS v1 corpora and writes checkpoints
to disk, and `-- continue-file` restores them in a later process for
continuous pretraining. Timing is measured in-language with `@time_ns`; on the
supplied 176,534-byte Turkish corpus (BOM/CRLF included) a 1000-step run took
about 1.2 s of training and reduced the held-out tail CE from 6.199 to 5.922 on
this host. In an interleaved A/B on the same corpus the optimized build ran
855 steps/s (10,435 tokens/s) against 441 steps/s for the previous build
(1.94x), and the model step alone is 3.26x faster (40.1 vs 130.8 us/token).
The KTS v1 conversion produced the same losses and byte-identical checkpoint
digest as the raw file. The remaining per-step cost is dominated by the fixed
8-bit SR AdamW quantization, which does not shrink with sequence length; 3x
end-to-end on this configuration was not reached (see docs/PRETRAINING.md 6.1).

To use every core, run independent workers as separate processes:
`kineta/scripts/parallel_train.sh <corpus> [workers] [steps] [out_dir] [lr...]`
compiles the CLI once and launches that many single-threaded runs with their
own checkpoints and logs. Measured on 18 logical CPUs: 4 workers aggregate
3,300 steps/s (~40,000 tokens/s, 96% scaling), 16 workers 7,872 steps/s
(~96,000 tokens/s). Peak RSS is 3.3 MB per process and stays flat over 3,000
steps (no leak); the optimizer's m/v scratch now lives in the state instead of
being mmap'd and freed every step. The comparison runs both top-k settings on the same
`T = 102400`-parameter model and honest loss trajectory; attention savings are
reported from the actual curriculum mix (the reference mix yields 70.7%, not a
hard-coded 22%). Supported pretraining content and the exact wire formats
(raw bytes → KFT byte fallback, KTS v1 u16 LE token stream, .kfw/.kfwo) are
specified in `docs/PRETRAINING.md`.

The Intel Arc iGPU path is real training too: `kineta/scripts/gpu_train.sh
<corpus> [steps] [batch] [seed] [seq_short] [seq_long]` emits
`kineta/src/gpu_train.lir` to OpenCL C (`lir build --emit-cl`), builds and
runs `kineta/gpu/kineta_gpu_host.zig` via the OpenCL C API (one 16-lane
work-group per sequence; coalesced head/backward gradient writes; parallel
8-bit SR AdamW groups; 16-way parallel MoE bias update), checks the GPU
gradient against the CPU reference (rel L2 error 0 at print precision) and
scores the held-out tail with the CPU forward. A sliding-window MLA ring
cache (`E2E_WIN=32`, RoPE tables extended to `E2E_MAXT=8192`) keeps the same
behavior for positions < 32 while bounding 4K–8K context cost. Measured on
1000 steps, batch 112, `sample_pretrain.txt`: 11.36 s, 88.1 steps/s, **120,312
tokens/s**, held-out tail CE 6.003295 → 6.13158 (seq kernel ~10.35 ms/step;
gradient check `5.328402` vs CPU `5.328402`, `grad_rel_l2_err=0`). A 12-step
batch sweep on the final kernel reached **226,479 tokens/s at batch 1024** and
**231,604 at batch 2048** (vs baseline medians 205,768 and 194,660, ~+10% and
~+19% from coalesced writes + parallel bias update). Baseline saturates at
~1024–1536 work-groups (187,998–191,548 tokens/s): the per-item working set
is 121,344 B of state/scratch + 87,552 B of gradients, so batch 2048 is
~248 MB against a 4 MiB L2/global cache, and ablations show memory traffic
dominates (implied ~70–85 GB/s against 85–93 GB/s measured read bandwidth).
Wider work-groups (lws 32–256) and local-memory prototypes measured slower
(or incorrect) and were rejected. Long-context checks pass with exact
gradients at 128/4096/8192 tokens; measured 4K batch 1024 = 233,819 tokens/s
and 8K batch 192 = 156,388 tokens/s. A single CPU process runs ~10–22k
tokens/s depending on batch; 16 CPU processes total ~96k tokens/s. See
`docs/PRETRAINING.md` §6.6 for the bottleneck profiles, ablations and
reproduction commands.

`kineta/src/all.lir` is the single import root for the reference modules. The
PDF-to-Lir mapping (what exists, what is library-level, what is not adopted
and why) lives in `docs/KINETA_LANGUAGE_MATRIX.md`.
