# Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
# Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
# All rights reserved.
#
# SPDX-License-Identifier: MIT
#
# Licensed under the MIT License

"""Check the Toffoli-heavy benchmark against a parity permutation."""

from __future__ import annotations

import numpy as np
import pytest
from qiskit import QuantumCircuit
from qiskit.quantum_info import Operator
from qiskit_support import supports_qiskit_translation

from mqt.core.bench import toffoli_heavy
from mqt.core.mlir import CompilationOptions, CompilerTarget, JeffProgram, OutputFormat, compile_program

if not supports_qiskit_translation():
    pytest.skip("Qiskit version has no compiler translation adapter", allow_module_level=True)


@pytest.mark.parametrize("triples", [1, 2])
def test_toffoli_heavy(triples: int) -> None:
    """Check for swapped controls, relative phases, and dirty scratch qubits that sampling can miss."""
    benchmark = toffoli_heavy.ToffoliHeavy(toffoli_heavy.Options(triples=triples))
    payload = benchmark.generate().to_qco().to_jeff().to_bytes()
    program = JeffProgram.from_bytes(payload).to_qco()
    # Expose each scratch lifetime on a separate wire so a dirty release remains observable.
    program.run_pass_pipeline("func.func(quantum-loop-unroll)")
    # Compute the AND, flip the target and uncompute once per triple.
    assert program.inspect().gate_counts.get("ccx", 0) <= 3 * triples
    circuit = program.to_qiskit()
    target = 3 * triples
    assert circuit.num_qubits == target + 1 + triples
    first = next(i for i, op in enumerate(circuit.data) if op.name == "measure")
    assert circuit.data[first].qubits == (circuit.qubits[target],)
    del circuit.data[first:]

    # Placement reuses one scratch wire and may reorder every input.
    device = CompilerTarget(
        target + 2,
        connectivity=CompilerTarget.Connectivity.all_to_all(),
        native_operations=CompilerTarget.NativeOperations.unrestricted(),
    )
    placed = compile_program(
        benchmark.generate(), target=device, output=OutputFormat.QISKIT, options=CompilationOptions(verify=True)
    )
    assert placed.num_qubits == target + 2
    placed.remove_final_measurements(inplace=True)

    # Undo the expected parity permutation on the rows with clean scratch.
    preparation = QuantumCircuit(target + 1)
    preparation.h(range(target))
    inputs = np.arange(1 << (target + 1))
    outputs = inputs.copy()
    for offset in range(0, target, 3):
        outputs ^= ((inputs >> offset) & 7 == 7) << target
    expected = Operator(preparation)
    for actual in (Operator(circuit), Operator.from_circuit(placed)):
        # A unitary block leaves no amplitude on dirty scratch outputs.
        assert Operator(actual.data[outputs, : len(outputs)]).equiv(expected, atol=1e-12, rtol=0)
