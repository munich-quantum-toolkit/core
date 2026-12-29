# Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
# Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
# All rights reserved.
#
# SPDX-License-Identifier: MIT
#
# Licensed under the MIT License

"""Check the routing benchmark against a directed Qiskit target."""

from __future__ import annotations

from math import pi

import numpy as np
import pytest
from qiskit.circuit import Parameter
from qiskit.circuit.library import CXGate, RXGate, RZGate
from qiskit.quantum_info import Operator
from qiskit.transpiler import Target
from qiskit_support import supports_qiskit_translation

from mqt.core.bench import CostMetric
from mqt.core.bench.routing import Routing
from mqt.core.mlir import CompilerTarget, OutputFormat, compile_program

if not supports_qiskit_translation():
    pytest.skip("Qiskit version has no compiler translation adapter", allow_module_level=True)


def test_routing_benchmark_layout() -> None:
    """Replay two required exchanges and independently compile the hidden circuit."""
    source = Target(num_qubits=3)
    source.add_instruction(CXGate(), {(2, 0): None, (2, 1): None})
    source.add_instruction(RXGate(pi / 2), name="rx_90")
    source.add_instruction(RZGate(Parameter("a")))
    case = Routing(CompilerTarget.from_qiskit(source), 12, seed=2, swaps=2)
    gates = CompilerTarget.for_gate_set(CompilerTarget.NativeOperations.from_qiskit(source))
    circuit = case.generate().to_qiskit(target=gates)
    assert circuit.depth() == case.depth == 12
    assert set(circuit.count_ops()) == {"cx", "rx_90", "rz"}

    # Pin a seeded draw across standard libraries. Each triple visits all three
    # pairs, which cannot share a static layout on the two directed edges.
    layout = case.initial_layout
    assert layout == [0, 2, 1]
    assert case.swaps == [(11, 1, 2), (23, 1, 2)]
    assert case.reference.metric == CostMetric.INSERTED_SWAPS
    assert case.evaluate(len(case.swaps), baseline=3).fraction_closed == 1
    exchanges = {index: (a, b) for index, a, b in case.swaps}
    pairs = []
    for index, inst in enumerate(circuit.data):
        if index in exchanges:
            a, b = exchanges[index]
            i, j = layout.index(a), layout.index(b)
            layout[i], layout[j] = b, a
        operands = tuple(circuit.find_bit(q).index for q in inst.qubits)
        if inst.name == "cx":
            pairs.append(operands)
        sites = tuple(layout[q] for q in operands)
        assert source.instruction_supported(inst.name, sites, parameters=inst.operation.params)
    assert pairs == [(1, 2), (1, 0), (2, 0), (2, 1), (2, 0), (1, 0)]

    compiled = compile_program(case.generate(), target=case.target, output=OutputFormat.QISKIT)
    np.testing.assert_allclose(Operator.from_circuit(compiled).data, Operator(circuit).data, atol=1e-10, rtol=0)
    with pytest.raises(ValueError, match="depth"):
        Routing(case.target, 5, swaps=1)
