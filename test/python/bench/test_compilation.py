# Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
# Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
# All rights reserved.
#
# SPDX-License-Identifier: MIT
#
# Licensed under the MIT License

"""Check compiler benchmarks against independent Qiskit circuits."""

from __future__ import annotations

from math import pi

import numpy as np
import pytest
from qiskit import QuantumCircuit
from qiskit.circuit import Parameter
from qiskit.circuit.library import CXGate, RXGate, RZGate
from qiskit.quantum_info import Operator, Pauli
from qiskit.transpiler import Target
from qiskit_support import supports_qiskit_translation

from mqt.core.bench import CostMetric, block_encoding, toffoli_heavy
from mqt.core.bench.hopping import Hopping, Method
from mqt.core.bench.max_cut import MaxCut
from mqt.core.bench.routing import Routing
from mqt.core.mlir import CompilerTarget, JeffProgram, OutputFormat, compile_program

if not supports_qiskit_translation():
    pytest.skip("Qiskit version has no compiler translation adapter", allow_module_level=True)


def test_block_encoding() -> None:
    """Check the LCU block since swapping its weights preserves the output probabilities."""
    program = block_encoding.BlockEncoding(block_encoding.Options(data_qubits=3)).generate().to_qco()
    program.run_pass_pipeline("func.func(quantum-loop-unroll)")
    circuit = program.to_qiskit()
    # Reading out the parity needs at most one Hadamard across all data qubits.
    assert circuit.count_ops().get("h", 0) <= 1
    first = next(i for i, op in enumerate(circuit.data) if op.name == "measure")
    assert circuit.data[first].qubits == (circuit.qubits[0],)
    del circuit.data[first:]

    # Fix the ancilla (the least significant bit) to zero on input and output.
    block = Operator(circuit).data[::2, ::2]
    expected = (3 * np.eye(8) + Pauli("XXX").to_matrix()) / 4
    np.testing.assert_allclose(block, expected, atol=1e-12, rtol=0)


@pytest.mark.parametrize("triples", [1, 2])
def test_toffoli_heavy(triples: int) -> None:
    """Check for swapped controls, relative phases, and dirty scratch qubits that sampling can miss."""
    benchmark = toffoli_heavy.ToffoliHeavy(toffoli_heavy.Options(triples=triples))
    payload = benchmark.generate().to_qco().to_jeff().to_bytes()
    program = JeffProgram.from_bytes(payload).to_qco()
    # Expose each scratch lifetime on a separate wire so a dirty release remains observable.
    program.run_pass_pipeline("func.func(quantum-loop-unroll)")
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
    placed = compile_program(benchmark.generate(), target=device, output=OutputFormat.QISKIT)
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
