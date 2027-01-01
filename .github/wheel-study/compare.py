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
import math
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
def _workloads() -> dict[str, Callable[[], bytes | str | dict[str, int]]]:
    from mqt.core import bench, mlir, qdmi
    from mqt.core.mlir import CompilerTarget as Target
    from mqt.core.mlir import OutputFormat as Output
    from mqt.core.mlir import compile_program

    seed = 91827
    opts = mlir.CompilationOptions(seed=seed)
    heron = Target.from_device(qdmi.Session().get_device("mqt.sc.ibm.heron"))
    gate = Target.OperationCapability
    ion = Target(
        100,
        connectivity=Target.Connectivity.all_to_all(),
        native_operations=Target.NativeOperations([
            gate("gpi", 1, 1),
            gate("gpi2", 1, 1),
            gate("zz", 2, 1, parameter_bounds=[(0.0, math.pi / 2)]),
            gate("measure", 1, 0),
            gate("reset", 1, 0),
        ]),
    )
    qft = bench.qft.QFT(bench.qft.Options(qubits=20, period_exponent=6)).generate()
    bits = "1011001" * 6
    ripple = bench.ripple_carry_adder.RippleCarryAdder(
        bench.ripple_carry_adder.Options(addend=bits, accumulator=bits[::-1])
    ).generate()
    qaoa = (
        bench.qaoa
        .QAOA(bench.qaoa.Options(qubits=100, depth=4))
        .generate()
        .bind_parameters({"gammas": [0.45 / (j + 1) for j in range(4)], "betas": [0.27 * (j + 1) for j in range(4)]})
    )
    tree = bench.hopping.Hopping([((i - 1) // 2, i) for i in range(1, 12)], seed=seed).generate()
    before = compile_program(tree, output=Output.QCO)
    after = compile_program(before, copy=True, target=heron, output=Output.QCO_OPTIMIZED, options=opts)
    source = 'OPENQASM 3; include "stdgates.inc"; input float[64] theta; qubit[144] q; ' + "".join(
        f"h q[{i}];rz(theta) q[{i}];h q[{i}];cx q[{i}],q[{i + 1}];" for i in range(143)
    )
    zx = compile_program(source, output=Output.QCO)
    optimized = compile_program(zx, copy=True, output=Output.QCO_OPTIMIZED, options=opts)
    simon = bench.simon.Simon(bench.simon.Options(hidden_bitstring="1101011010001111")).generate()
    circuit = compile_program(simon, output=Output.QCO_OPTIMIZED)
    return {
        "QFT 20 / Heron / QIR": lambda: compile_program(
            qft, target=heron, output=Output.QIR_BASE, copy=True, options=opts
        ).to_bitcode(),
        "Ripple 42 / ZZ / QASM3": lambda: (
            compile_program(ripple, target=ion, output=Output.OPENQASM3, copy=True, options=opts).source
        ),
        "QAOA 100 / Heron / QIR": lambda: compile_program(
            qaoa, target=heron, output=Output.QIR_BASE, copy=True, options=opts
        ).to_bitcode(),
        "ZX / symbolic 144": lambda: mlir.verify(zx, optimized, method=mlir.VerificationMethod.ZX).verdict.name,
        "DD / tree 12": lambda: mlir.verify(before, after, method=mlir.VerificationMethod.CONSTRUCTION).verdict.name,
        "DD / Simon 16": lambda: mlir.sample(circuit, shots=1024, seed=seed),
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
            if elapsed >= 25_000_000 or count == 128:
                break
        assert output
        if isinstance(output, dict):
            assert sum(output.values()) == 1024
            output = json.dumps(output, sort_keys=True)
        if isinstance(output, str):
            if case.startswith(("ZX /", "DD / tree")):
                assert output in {"EQUIVALENT", "EQUIVALENT_UP_TO_GLOBAL_PHASE"}, output
            output = output.encode()
        data[case] = [elapsed / count, hashlib.sha256(output).hexdigest()]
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
        print("\nMedian paired wall times on CPython 3.13, 12 alternating rounds after warmup.", file=summary)
    results = {}
    with Path("results/runtime.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["round", "case", "policy", "ns", "digest"])
        for rep in range(-2, 12):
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
