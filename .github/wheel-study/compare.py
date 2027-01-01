#!/usr/bin/env python3
# Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
# Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
# All rights reserved.
#
# SPDX-License-Identifier: MIT
#
# Licensed under the MIT License
"""Interleave installed wheels on the same runner, excluding setup from timing."""

from __future__ import annotations

import csv
import hashlib
import json
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Callable


# Only the worker environments have the wheel installed.
# ruff: file-ignore[import-outside-top-level]
def _workloads() -> dict[str, Callable[[], dict[str, int]]]:
    from mqt.core import bench, mlir
    from mqt.core.mlir import OutputFormat as Output
    from mqt.core.mlir import compile_program

    seed = 91827
    simon = bench.simon.Simon(bench.simon.Options(hidden_bitstring="1101011010001111")).generate()
    circuit = compile_program(simon, output=Output.QCO_OPTIMIZED)
    ghz = compile_program(bench.ghz.GHZ(bench.ghz.Options(qubits=128)).generate(), output=Output.QCO_OPTIMIZED)
    qft = compile_program(
        bench.qft.QFT(bench.qft.Options(qubits=64, period_exponent=18)).generate(), output=Output.QCO_OPTIMIZED
    )
    return {
        "Simon 16 / 1024": lambda: mlir.sample(circuit, shots=1024, seed=seed),
        "Simon 16 / 1": lambda: mlir.sample(circuit, shots=1, seed=seed),
        "Simon 16 / 16384": lambda: mlir.sample(circuit, shots=16384, seed=seed),
        "GHZ 128 / 1024": lambda: mlir.sample(ghz, shots=1024, seed=seed),
        "QFT 64 / 1024": lambda: mlir.sample(qft, shots=1024, seed=seed),
    }


def run() -> None:
    """Time one warm batch per case and preserve the last output digest."""
    data = {}
    for case, task in _workloads().items():
        task()
        start = time.perf_counter_ns()
        count = 0
        while True:
            count += 1
            output = task()
            elapsed = time.perf_counter_ns() - start
            if elapsed >= 200_000_000:
                break
        assert sum(output.values()) == int(case.split()[-1])
        digest = hashlib.sha256(json.dumps(output, sort_keys=True).encode()).hexdigest()
        data[case] = [elapsed / count, digest]
    json.dump(data, sys.stdout)


def _metrics(policy: str) -> dict[str, float]:
    path = Path("results") / f"metrics-{os.environ['PLATFORM']}-{policy}"
    info = json.loads(next(path.rglob("metrics.json")).read_text())
    values: dict[str, float] = {"Build and test (min)": info["elapsed_s"] / 60}
    for key, seconds in info["active_s"].items():
        values[f"{key} active (min)"] = seconds / 60
    for key, peak in info["peak_bytes"].items():
        values[f"{key} (GiB)"] = peak / 2**30
    for name, wheel in info["wheels"].items():
        for key, size in wheel.items():
            values[f"{name.split('-')[3]} {key} (MiB)"] = size / 2**20
    return values


def compare() -> None:
    """Reverse execution order each round and check the paired results."""
    policies = ("staging", "thin")
    with Path(os.environ["GITHUB_STEP_SUMMARY"]).open("a", encoding="utf-8") as summary:
        print("🤖 *AI text below* 🤖\n\n##", os.environ["PLATFORM"], file=summary)
        print("\n| Measure | Staging | ThinLTO | Change |\n|---|---:|---:|---:|", file=summary)
        a, b = map(_metrics, policies)
        for key, x in a.items():
            y = b[key]
            change = f"{y / x - 1:+.1%}" if x else "n/a"
            print(f"| {key} | {x:.2f} | {y:.2f} | {change} |", file=summary)
        print(
            "\nSampled once per second. Tool RSS includes shared pages. Host use includes runner overhead.",
            file=summary,
        )
        print("\nMedian paired wall times on CPython 3.13, 24 alternating rounds after warmup.", file=summary)
    results = {}
    with Path("results/runtime.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["round", "case", "policy", "ns", "digest"])
        for rep in range(-2, 24):
            pair = {}
            for policy in policies if rep % 2 == 0 else reversed(policies):
                python = Path(policy) / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
                pair[policy] = json.loads(subprocess.check_output([str(python), "-I", __file__, "run"]))  # ruff: ignore[subprocess-without-shell-equals-true]
                for case, (ns, digest) in pair[policy].items():
                    writer.writerow([rep, case, policy, ns, digest])
                stream.flush()
            for case, (x, digest) in pair["staging"].items():
                y, other = pair["thin"][case]
                assert digest == other, (case, rep, digest, other)
                if rep >= 0:
                    results.setdefault(case, []).append((x / 1e6, y / 1e6, y / x - 1))
    with Path(os.environ["GITHUB_STEP_SUMMARY"]).open("a", encoding="utf-8") as summary:
        print("\n| Workload | Staging (ms) | ThinLTO (ms) | Change |\n|---|---:|---:|---:|", file=summary)
        for case, rows in results.items():
            x, y, delta = map(statistics.median, zip(*rows, strict=True))
            print(f"| {case} | {x:.2f} | {y:.2f} | {delta:+.1%} |", file=summary)


if __name__ == "__main__":
    if len(sys.argv) > 1:
        run()
    else:
        compare()
