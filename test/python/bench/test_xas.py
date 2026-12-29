# Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
# Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
# All rights reserved.
#
# SPDX-License-Identifier: MIT
#
# Licensed under the MIT License

"""Check the XAS benchmark against independent time evolution."""

from __future__ import annotations

from math import pi

import numpy as np
import pytest
from qiskit.quantum_info import Statevector
from qiskit_support import supports_qiskit_translation

from mqt.core.bench import xas
from mqt.core.mlir import CompilerTarget, JeffProgram, OutputFormat, compile_program

if not supports_qiskit_translation():
    pytest.skip("Qiskit version has no compiler translation adapter", allow_module_level=True)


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
