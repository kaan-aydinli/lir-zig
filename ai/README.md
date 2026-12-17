# NOEMA v3

This directory contains the repository's active AI architecture: **NOEMA v3**, implemented in pure LIR. Other model implementations have been removed; compiler/runtime tests and general LIR tooling are kept where they are not architecture-specific.

## Training and inference entry points

- `noema_v3_train_cli.lir` — training and evaluation on prepared NV3D SoA corpora.
- `noema_v3_infer_cli.lir` — standalone NPG-v3 inference with KHG evidence gating.
- `noema_v3_chat_backend.lir` — the chat adapter used by `apps/noema-chat`.
- `noema_v3_upload_trainer.lir` — validation and training for user-uploaded corpora.
- `noema_v3_promote_cli.lir` — fail-closed checkpoint promotion through the lexicographic Q gate.
- `noema_v3_phase9_bench_cli.lir` — scaled, multi-shard training and evaluation.

The shared implementation is under `src/noema_v3/`; corpora, fixtures, checkpoints, audit scripts and measured reports are under `noema_v3/`. The web application serves only this v3 model path.

## Build and test

```sh
zig build -Doptimize=ReleaseFast
python3 ai/run_tests.py
python3 ai/noema_v3/phase0_audit.py
python3 ai/noema_v3/phase1_audit.py
# Continue with phase2_audit.py through phase10_prod_audit.py as needed.
python3 ai/noema_v3/server_smoke.py
```

Run the upload-trainer and chat-backend build commands documented in [`apps/noema-chat/README.md`](../apps/noema-chat/README.md) before the end-to-end server checks.

## Evidence limits

The checked-in reports describe local corpus, checkpoint and compute configurations. They are not matched-budget comparisons against external models, and they do not establish global or frontier superiority. Quality claims should be restricted to the reported held-out BPB, calibration, verification and production-audit results.
