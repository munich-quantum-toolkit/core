#!/usr/bin/env python3
# Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
# Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
# All rights reserved.
#
# SPDX-License-Identifier: MIT
#
# Licensed under the MIT License

"""Train the installed extension and command line tool."""

# Only invoke build tools and the installed CLI with fixed arguments or local paths.
# ruff: file-ignore[subprocess-without-shell-equals-true, start-process-with-partial-path]

from __future__ import annotations

import os
import subprocess
from fractions import Fraction
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from mqt.core import bench, dd, mlir, qdmi
from mqt.core.mlir import CompilerTarget, OutputFormat, VerificationMethod, compile_program


def compile_benchmarks() -> None:
    """Map structured programs and flat gate sequences to different native gate sets."""
    devices = qdmi.Session()
    heron = CompilerTarget.from_device(devices.get_device("mqt.sc.ibm.heron"))
    emerald = CompilerTarget.from_device(devices.get_device("mqt.sc.iqm.emerald"))
    sites = 100
    gate = CompilerTarget.OperationCapability

    def target(connectivity: CompilerTarget.Connectivity, *gates: CompilerTarget.OperationCapability) -> CompilerTarget:
        return CompilerTarget(
            sites,
            connectivity=connectivity,
            native_operations=CompilerTarget.NativeOperations([*gates, gate("measure", 1, 0)]),
        )

    # Use the native gates and angle bounds reported by Braket for AQT and IonQ.
    complete = CompilerTarget.Connectivity.all_to_all()
    aqt = target(complete, gate("prx", 1, 2), gate("rz", 1, 1), gate("xx", 2, 1))
    ionq = target(complete, gate("gpi", 1, 1), gate("gpi2", 1, 1), gate("zz", 2, 1, parameter_bounds=[(0, np.pi / 2)]))
    ring = target(
        CompilerTarget.Connectivity([(i, (i + 1) % sites) for i in range(sites)]), gate("u", 1, 3), gate("cz", 2, 0)
    )

    routing = bench.routing.Routing(heron, depth=36, swaps=5)
    qft = bench.qft.QFT(bench.qft.Options(frequency="01" * 40))
    adder = bench.ripple_carry_adder.RippleCarryAdder(
        bench.ripple_carry_adder.Options(addend="1011" * 8, accumulator="0110" * 8)
    )
    qaoa = bench.qaoa.QAOA(bench.qaoa.Options(qubits=96, depth=3))
    max_cut = qaoa.generate().bind_parameters({"gammas": [0.2, 0.4, 0.7], "betas": [0.6, 0.3, 0.1]})
    ansatz = bench.vqe_ansatz.VQEAnsatz(bench.vqe_ansatz.Options(qubits=48, depth=5))
    vqe = ansatz.generate().bind_parameters({"thetas": np.linspace(-2, 2, ansatz.num_parameters)})
    phase = bench.qpe.QPE(bench.qpe.Options(precision=20, phase=Fraction(1, 7), method=bench.qpe.Method.ITERATIVE))
    options = mlir.CompilationOptions(seed=42)
    compile_program(routing.generate(), target=heron, output=OutputFormat.OPENQASM3, options=options)
    compile_program(qft.generate(), target=heron, output=OutputFormat.QIR_BASE, options=options).to_bitcode()
    compile_program(adder.generate(), target=ring, output=OutputFormat.OPENQASM2, options=options)
    compile_program(adder.generate(), target=aqt, output=OutputFormat.OPENQASM3, options=options)
    if find_spec("qiskit") is not None:
        # OpenQASM 2 resolves the dynamic qubit indices before Qiskit export.
        circuit = compile_program(max_cut.to_openqasm2(copy=True), output=OutputFormat.QISKIT)
        compile_program(circuit, target=heron, output=OutputFormat.QPY, options=options)

    compile_program(max_cut, target=ionq, output=OutputFormat.OPENQASM3, options=options)
    compile_program(vqe, target=emerald, output=OutputFormat.IQM_JSON, options=options)

    counts = mlir.sample(adder.generate(), target=qdmi.open_ddsim_device(sites), shots=1024, seed=42)
    assert counts == {adder.expected_result: 1024}

    # The console script compiles in the extension and simulates in the native executable.
    with TemporaryDirectory() as output:
        source = Path(output) / "adder.qasm"
        adder.generate().to_openqasm2().write(source)
        static = source.with_suffix(".bc")
        subprocess.run(["mqt-core", "compile", source, "--emit=qir-base", "-o", static], check=True)
        adaptive = Path(output) / "phase.bc"
        jeff = compile_program(phase.generate(), output=OutputFormat.JEFF).to_bytes()
        compile_program(mlir.JeffProgram.from_bytes(jeff), output=OutputFormat.QIR_ADAPTIVE).write_bitcode(adaptive)
        for path in (static, adaptive):
            subprocess.run(
                ["mqt-core", "simulate", path, "--shots=1024", "--seed=42"], check=True, stdout=subprocess.DEVNULL
            )


def simulate_benchmarks() -> None:
    """Sample large structured states and materialize smaller dense states."""
    qaoa = bench.qaoa.QAOA(bench.qaoa.Options(qubits=14, depth=2))
    state = mlir.simulate(qaoa.generate().bind_parameters({"gammas": [0.15, 0.6], "betas": [0.44, 0.23]}))
    np.testing.assert_allclose(np.linalg.norm(state), 1)
    ansatz = bench.vqe_ansatz.VQEAnsatz(bench.vqe_ansatz.Options(qubits=14, depth=2))
    circuit = ansatz.generate().bind_parameters({"thetas": np.linspace(-2, 2, ansatz.num_parameters)})
    shots = 1 << 18
    counts = mlir.sample(circuit, shots=shots, seed=42)
    assert sum(counts.values()) == shots
    walk = bench.hopping.Hopping([(i, i + 1) for i in range(8)])
    package = dd.DDPackage(9)
    matrix = compile_program(walk.generate(), output=OutputFormat.QCO_OPTIMIZED).build_functionality(package)
    initial = package.w_state(9)
    evolved = package.matrix_vector_multiply(matrix, initial)
    np.testing.assert_allclose(evolved.get_vector(), matrix.get_matrix(9) @ initial.get_vector(), atol=1e-12)

    # Measure each Fourier bit after its Hadamard. This lets the DD sampler
    # branch on observed prefixes without building the full output state.
    qft = bench.qft.QFT(bench.qft.Options(frequency="01" * 48))
    program = qft.generate().to_qco()
    program.run_pass_pipeline("func.func(quantum-loop-unroll),canonicalize,measurement-lifting")
    counts = mlir.sample(program, shots=shots, seed=42)
    assert sum(counts.values()) == shots
    assert qft.evaluate(counts).total_variation_distance < 0.02

    for benchmark in (
        bench.grover_weak_measurement.Grover(bench.grover_weak_measurement.Options(marked_bitstring="101010")),
        bench.block_encoding.BlockEncoding(bench.block_encoding.Options(data_qubits=32)),
        bench.repeat_until_success.RepeatUntilSuccess(),
        bench.ghz.GHZ(bench.ghz.Options(qubits=256)),
        bench.grover.Grover(bench.grover.Options(marked_bitstring="10101" * 4, iterations=10)),
        bench.syndrome_measurement_and_correction.SyndromeMeasurementAndCorrection(
            bench.syndrome_measurement_and_correction.Options(data_qubits=9)
        ),
    ):
        program = compile_program(benchmark.generate(), output=OutputFormat.QCO_OPTIMIZED)
        info = program.inspect()
        assert info.num_gates > 0
        counts = mlir.sample(program, shots=shots, seed=42)
        assert sum(counts.values()) == shots


def verify_benchmarks() -> None:
    """Check compiled circuits with DDs and the ZX calculus."""
    for width, method in (
        (16, VerificationMethod.CONSTRUCTION),
        (20, VerificationMethod.ALTERNATING),
        (128, VerificationMethod.ZX),
    ):
        hopping = bench.hopping.Hopping([(i, i + 1) for i in range(width - 1)])
        before = hopping.generate().to_qco()
        after = compile_program(before, target=hopping.target, output=OutputFormat.QCO_OPTIMIZED, copy=True)
        result = before.verify(after, method=method)
        assert result.verdict == mlir.VerificationVerdict.EQUIVALENT, result.verdict

    qft = bench.qft.QFT(bench.qft.Options(frequency="01" * 16))
    source = qft.generate().to_qco()
    source.run_pass_pipeline("func.func(quantum-loop-unroll)")
    optimized = compile_program(source, output=OutputFormat.QCO_OPTIMIZED, copy=True)
    relation = mlir.VerificationRelation.TERMINAL_PROBABILITIES
    # An all-input proof lets the DD verifier cancel common gates before
    # it has to propagate a fixed input through the transform.
    for method in (VerificationMethod.ZX, VerificationMethod.ALTERNATING):
        result = source.verify(optimized, method=method, relation=relation)
        assert result.verdict == mlir.VerificationVerdict.EQUIVALENT, result.verdict


if __name__ == "__main__":
    # Train against the bundled devices even when a host configuration hides them.
    with TemporaryDirectory() as directory:
        config = Path(directory) / "qdmi.json"
        config.write_text('{"schema-version": 1, "qdmi": {"devices": []}}', encoding="utf-8")
        os.environ["MQT_CORE_QDMI_CONFIG_FILE"] = str(config)
        os.environ.pop("MQT_CORE_QDMI_MANIFEST_DIRS", None)
        os.environ.pop("MQT_CORE_QDMI_CONFIG_JSON", None)
        compile_benchmarks()
        simulate_benchmarks()
        verify_benchmarks()
