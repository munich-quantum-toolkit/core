# Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
# Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
# All rights reserved.
#
# SPDX-License-Identifier: MIT
#
# Licensed under the MIT License

"""Check native CX costs and unitaries for hopping and MaxCut."""

from __future__ import annotations

from math import pi

import numpy as np
import pytest
from qiskit import QuantumCircuit
from qiskit.quantum_info import Operator, Pauli
from qiskit_support import supports_qiskit_translation

from mqt.core.bench import CostMetric
from mqt.core.bench.hopping import Hopping, Method
from mqt.core.bench.max_cut import MaxCut
from mqt.core.mlir import OutputFormat, compile_program

if not supports_qiskit_translation():
    pytest.skip("Qiskit version has no compiler translation adapter", allow_module_level=True)


@pytest.mark.parametrize("method", [Method.GROUPED, Method.SEPARATE, None])
def test_native_cx_benchmark(method: Method | None) -> None:
    """Compare the source, placed reference and compilation to the defining unitary."""
    edges = [(0, 1), (1, 2), (1, 3), (3, 4)]
    case = MaxCut(edges) if method is None else Hopping(edges, method=method)
    layout = case.initial_layout
    wires = [layout.index(i) for i in range(5)]
    ideal = QuantumCircuit(5)
    if method is None:
        ideal.h(wires)
        for a, b in edges:
            ideal.rzz(-case.angle, wires[a], wires[b])
        ideal.rx(pi / 4, wires)
    else:
        # The first leaf (0) and its neighbor (1) carry the X and Y factors.
        angle = case.angle / 2
        for word in ("ZZZXX", "ZZZYY"):
            ideal.unitary(np.cos(angle) * np.eye(32) - 1j * np.sin(angle) * Pauli(word).to_matrix(), wires)

    reference = case.generate_reference().to_qiskit()
    assert case.reference.metric == CostMetric.NATIVE_CX_COUNT
    assert reference.count_ops()["cx"] == case.reference.minimum == 8
    target = case.target
    compiled = compile_program(case.generate(), target=target, output=OutputFormat.QISKIT)
    expected = Operator(ideal).data
    np.testing.assert_allclose(Operator(case.generate().to_qiskit()).data, expected, atol=1e-10, rtol=0)
    for result, sites in ((reference, layout), (compiled, range(target.num_sites))):
        for gate in result.data:
            operands = [sites[result.find_bit(q).index] for q in gate.qubits]
            params = gate.operation.params
            assert target.supports_operation(gate.name, len(operands), len(params), operands, parameters=params)
        np.testing.assert_allclose(Operator.from_circuit(result).data, expected, atol=1e-10, rtol=0)
    cost = compiled.count_ops()["cx"]
    assert case.evaluate(cost).excess == cost - 8
    with pytest.raises(ValueError, match="minimum"):
        case.evaluate(7)
