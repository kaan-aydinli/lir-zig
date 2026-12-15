#!/usr/bin/env python3
"""Before/after benchmark for the arithmetic code-generation changes.

Two workloads:

  div_const_loop.lir  - the shape this change fixes: a loop that divides by a
                        constant, inside a function that owns a stack frame.
                        Reports ns per iteration from the program itself.
  speed_compare/*.lir - the repository's existing suite, timed end to end.

Both compilers are passed in explicitly so the comparison is reproducible:
build the binary from the commit you want and pass its path.

  python3 bench/arith/compare.py --base /tmp/lir_base --new ./zig-out/bin/lir
"""
from __future__ import annotations

import argparse
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SPEED = ROOT / "bench" / "speed_compare"
SUITE = (
    "fib_mod_30m", "branch_mix_30m", "collatz_sequence_1m",
    "prime_count_500k", "bitwise_hash_20m", "nested_matrix_loop_4m",
    "mandelbrot_fixed_2d", "tak_recursive_27", "fib_recursive_38",
)


def build(compiler: str, source: Path, out: Path) -> None:
    proc = subprocess.run([compiler, "build", str(source), "-O2", "-o", str(out)],
                          capture_output=True, text=True)
    if proc.returncode:
        raise SystemExit(f"build failed: {source}\n{proc.stdout}{proc.stderr}")


def ns_per_iter(binary: Path, repeats: int) -> float:
    samples = []
    for _ in range(repeats):
        proc = subprocess.run([str(binary)], capture_output=True, text=True)
        for line in proc.stdout.splitlines():
            if line.startswith("NS_PER_ITER="):
                samples.append(float(line.split("=")[1]))
        assert len(samples) > 0, proc.stdout
    return statistics.median(samples)


def wall_ms(binary: Path, repeats: int) -> float:
    samples = []
    for _ in range(repeats):
        start = time.perf_counter_ns()
        subprocess.run([str(binary)], capture_output=True)
        samples.append((time.perf_counter_ns() - start) / 1e6)
    return statistics.median(samples)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True, help="compiler built from the base commit")
    ap.add_argument("--new", required=True, help="compiler built with the change")
    ap.add_argument("--repeats", type=int, default=11)
    args = ap.parse_args()

    with tempfile.TemporaryDirectory() as tmp:
        tmpd = Path(tmp)

        print("div_const_loop.lir (ns per iteration, lower is better)")
        rows = []
        for tag, comp in (("base", args.base), ("new", args.new)):
            binary = tmpd / f"dcl_{tag}"
            build(comp, ROOT / "bench" / "arith" / "div_const_loop.lir", binary)
            rows.append((tag, ns_per_iter(binary, args.repeats)))
        (bt, bv), (nt, nv) = rows
        print(f"  {bt:5} {bv:8.4f} ns")
        print(f"  {nt:5} {nv:8.4f} ns   {100 * (nv - bv) / bv:+.1f}%\n")

        print("speed_compare suite (median wall time, process startup included)")
        tot = {"base": 0.0, "new": 0.0}
        for name in SUITE:
            src = SPEED / f"{name}.lir"
            vals = {}
            for tag, comp in (("base", args.base), ("new", args.new)):
                binary = tmpd / f"{name}_{tag}"
                build(comp, src, binary)
                vals[tag] = wall_ms(binary, args.repeats)
                tot[tag] += vals[tag]
            delta = 100 * (vals["new"] - vals["base"]) / vals["base"]
            print(f"  {name:24} {vals['base']:7.1f} -> {vals['new']:7.1f} ms  {delta:+6.1f}%")
        delta = 100 * (tot["new"] - tot["base"]) / tot["base"]
        print(f"  {'TOTAL':24} {tot['base']:7.1f} -> {tot['new']:7.1f} ms  {delta:+6.1f}%")
    return 0


if __name__ == "__main__":
    sys.exit(main())
