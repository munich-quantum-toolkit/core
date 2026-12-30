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
from qiskit.quantum_info import Operator, Pauli, Statevector
from qiskit.transpiler import Target
from qiskit_support import supports_qiskit_translation

from mqt.core.bench import CostMetric, block_encoding, toffoli_heavy, xas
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
    # SELECT needs at most three CX gates. Parity readout adds two CX gates and one Hadamard.
    counts = program.inspect().gate_counts
    assert counts.get("cx", 0) <= 5
    assert counts.get("h", 0) <= 1
    circuit = program.to_qiskit()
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


@pytest.mark.parametrize("time_index", [0, 2])
def test_xas(time_index: int) -> None:
    """Check both probe branches since permuting mode energies preserves the counts."""
    sites = 5
    width = 2 * (sites + 1)
    benchmark = xas.XAS(xas.Options(sites=sites, time_index=time_index))
    payload = benchmark.generate().to_qco().to_jeff().to_bytes()
    program = JeffProgram.from_bytes(payload).to_qco()
    program.run_pass_pipeline("func.func(quantum-loop-unroll)")
    device = CompilerTarget(
        width,
        connectivity=CompilerTarget.Connectivity([(i, i + 1) for i in range(width - 1)]),
        native_operations=CompilerTarget.NativeOperations.unrestricted(),
    )
    placed = compile_program(benchmark.generate(), target=device, output=OutputFormat.QISKIT)

    # Evolve a local excitation in site space, then express it in momentum order.
    identity = np.eye(sites)
    shift = np.roll(identity, 1, axis=1)
    hamiltonian = 3 * identity - shift - shift.T
    energies, vectors = np.linalg.eigh(hamiltonian)
    amplitudes = vectors @ (np.exp(-1j * time_index * pi / 6 * energies) * vectors[0])
    initial = np.fft.fft(identity[:, 0], norm="ortho")
    evolved = np.fft.fft(amplitudes, norm="ortho")

    # The probe is the low bit of each block. Include the final H or S† then H.
    modes = 2 << np.arange(sites)
    real, imag = np.zeros((2, 1 << (sites + 1)), dtype=complex)
    for state, phase in ((real, 1), (imag, -1j)):
        state[modes] = (initial + phase * evolved) / 2
        state[modes + 1] = (initial - phase * evolved) / 2
    expected = Statevector(np.kron(real, imag))

    for circuit in (program.to_qiskit(), placed):
        layout = circuit.layout.final_index_layout() if circuit.layout else list(range(width))
        # Restoring jeff can introduce temporary bits before the result stores.
        first = next(i for i, op in enumerate(circuit.data) if op.name == "measure")
        measured = {}
        for op in circuit.data[first:]:
            if op.name == "measure":
                measured[op.clbits[0]] = circuit.find_bit(op.qubits[0]).index
            else:
                assert op.name == "store"
                measured[op.operation.lvalue.var] = measured[op.operation.rvalue.var]
        (result,) = (reg for reg in circuit.cregs if len(reg) == 2)
        assert [measured[bit] for bit in result] == [layout[0], layout[sites + 1]]
        del circuit.data[first:]
        assert Statevector.from_circuit(circuit).equiv(expected, atol=1e-12, rtol=0)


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
