# Copyright (c) 2023 - 2027 Chair for Design Automation, TUM
# Copyright (c) 2025 - 2027 Munich Quantum Software Company GmbH
# All rights reserved.
#
# SPDX-License-Identifier: MIT
#
# Licensed under the MIT License

"""Check the block-encoding benchmark against its defining matrix."""

from __future__ import annotations

import numpy as np
import pytest
from qiskit.quantum_info import Operator, Pauli
from qiskit_support import supports_qiskit_translation

from mqt.core.bench import block_encoding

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
