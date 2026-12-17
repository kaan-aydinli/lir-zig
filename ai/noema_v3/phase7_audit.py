#!/usr/bin/env python3
"""NOEMA v3 Phase 7 gate audit: topic framing, multishard streaming and kernels."""
from __future__ import annotations

import pathlib
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
LIR_BIN = ROOT / "zig-out" / "bin" / "lir"
ERRORS: list[str] = []
CHECKS = 0


def check(cond: bool, msg: str) -> None:
    global CHECKS
    CHECKS += 1
    if cond:
        print(f"  [OK]   {msg}")
    else:
        print(f"  [FAIL] {msg}")
        ERRORS.append(msg)


def main() -> int:
    print("=== NOEMA v3 Phase 7 Audit ===")

    # The v3 corpus, upload UI, server parser and SoA packer share one framing token.
    soa_lir = (ROOT / "ai/src/noema_v3/noema_v3_soa.lir").read_text(encoding="utf-8")
    server_mjs = (ROOT / "apps/noema-chat/server.mjs").read_text(encoding="utf-8")
    pretrain_html = (ROOT / "apps/noema-chat/pretraining.html").read_text(encoding="utf-8")
    corpora = [
        ROOT / "ai/noema_v3/corpus_prod_foundation.tr.txt",
        ROOT / "ai/noema_v3/prod_bridge_scaffold.tr.txt",
    ]
    check("nv3_soa_pack_veriayrimi" in soa_lir, "NOEMA v3 SoA packer exposes topic framing")
    check("Buffer.from('<veriayrimi>'" in server_mjs, "chat server splits uploads on the v3 topic delimiter")
    check("&lt;veriayrimi&gt;" in pretrain_html, "pretraining page documents the v3 topic delimiter")
    for corpus in corpora:
        check(corpus.exists(), f"v3 production corpus exists: {corpus.name}")
        if corpus.exists():
            text = corpus.read_text(encoding="utf-8")
            check("<veriayrimi>" in text, f"{corpus.name} contains topic boundaries")

    # Static purity and multishard streaming/kernel structure.
    kernels_lir = (ROOT / "ai/src/noema_v3/noema_v3_kernels.lir").read_text(encoding="utf-8")
    mt_lir = (ROOT / "ai/src/noema_v3/noema_v3_scale_mt.lir").read_text(encoding="utf-8")
    check(
        "while (k + 4) <= out_dim" in kernels_lir and "while (o + 4) <= out_dim" in kernels_lir,
        "v3 linear forward/backward kernels use four-way unrolling",
    )
    check(
        '@thread_create("nv3_dp_worker_main"' in mt_lir and "@thread_join(" in mt_lir,
        "v3 multishard trainer uses native fork-join workers",
    )
    check(
        "nv3_soa_stream_window" in mt_lir,
        "v3 multishard trainer streams document windows from SoA shards",
    )

    # Run the corresponding v3 multishard regression fixture.
    lir_test = "ai/tests/noema_v3_10_phase7_mt_multishard.lir"
    expected = (ROOT / "ai/tests/noema_v3_10_phase7_mt_multishard.expected").read_text(encoding="utf-8").strip()
    for backend in ("native",):
        result = subprocess.run(
            [str(LIR_BIN), "run", f"--backend={backend}", lir_test],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        check(
            result.returncode == 0 and result.stdout.strip() == expected,
            f"{lir_test} passes on {backend}",
        )

    print(f"\nPHASE 7 AUDIT: {CHECKS - len(ERRORS)}/{CHECKS} checks PASS, {len(ERRORS)} errors")
    return 1 if ERRORS else 0


if __name__ == "__main__":
    raise SystemExit(main())
