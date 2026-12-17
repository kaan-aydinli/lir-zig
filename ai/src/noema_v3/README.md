# NOEMA v3: training and inference

NOEMA v3 is the active AI architecture in this repository. Its pure-LIR implementation combines the EK-HNB causal memory, HAIB fast associative memory, LIR-PreOpt optimizer, KHG evidence/hypothesis graph, symbolic verification kernels and byte-valid weight generation. Model input and output are raw UTF-8; inference uses NPG-v3 checkpoints and NV3G synthesis graphs.

## Source map

- `ai/src/noema_v3/` — shared model, training, checkpoint, ingestion, proof-search and synthesis modules.
- `ai/noema_v3_train_cli.lir`, `ai/noema_v3_infer_cli.lir`, `ai/noema_v3_chat_backend.lir` — training, standalone inference and chat entry points.
- `ai/noema_v3_upload_trainer.lir`, `ai/noema_v3_promote_cli.lir`, `ai/noema_v3_phase9_bench_cli.lir` — uploaded-corpus training, guarded promotion and scaled benchmarks.
- `ai/noema_v3/corpus_locked/`, `corpus_v3_multishard/`, `fixtures/` and `data/` — training/evaluation data, split manifests and numerical/causality contracts.
- `ai/noema_v3/checkpoints/` and `reports/` — checked-in model artifacts and measured reports.
- `apps/noema-chat/` — the web interface and HTTP adapter for this architecture.

## Verification gates

Run the phase audits in order when validating a full checkout:

```sh
python3 ai/noema_v3/phase0_audit.py
python3 ai/noema_v3/phase1_audit.py
python3 ai/noema_v3/phase2_audit.py
python3 ai/noema_v3/phase3_audit.py
python3 ai/noema_v3/phase4_audit.py
python3 ai/noema_v3/phase5_audit.py
python3 ai/noema_v3/phase6_audit.py
python3 ai/noema_v3/phase7_audit.py
python3 ai/noema_v3/phase8_audit.py
python3 ai/noema_v3/phase9_audit.py
python3 ai/noema_v3/phase10_prod_audit.py
python3 ai/noema_v3/server_smoke.py
```

The audits cover numeric gradients, causality and document resets, SoA/checkpoint integrity, held-out training behavior, KHG proof and provenance gates, lexicographic checkpoint promotion, multishard streaming, deterministic synthesis and the live chat/upload flow. `python3 ai/run_tests.py` runs the LIR fixture suite; `zig build test` covers compiler/runtime regressions.

## Current measured evidence

`phase6_promotion_report.json` records a promoted checkpoint at locked-test BPB **5.739479** and ECE **0.118530**, compared with **6.083383** and **0.168306** for its base checkpoint. The phase 9 scaled report records locked-test BPB **5.929397**, ECE **0.197147**, and **12/12** neuro-symbolic proof cases for that benchmark configuration.

These are local results on the documented data and compute budgets. They are not an equal-compute comparison against other architectures and do not support a global or frontier-superiority claim. The production and training audits remain the acceptance gates for this implementation.
