# Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
# Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
# All rights reserved.
#
# SPDX-License-Identifier: MIT
#
# Licensed under the MIT License

"""Tests for QDMIEstimator."""

from __future__ import annotations

import numpy as np
import pytest
from qiskit import QuantumCircuit
from qiskit.circuit import ClassicalRegister, Clbit, Parameter
from qiskit.quantum_info import SparsePauliOp

from mqt.core.plugins.qiskit import QDMIBackend, QDMIEstimator
from mqt.core.qdmi import open_ddsim_device


@pytest.fixture
def backend() -> QDMIBackend:
    """Open a device for the estimator tests.

    Returns:
        A DDSIM backend with enough sites for the two-qubit circuits.
    """
    return QDMIBackend(open_ddsim_device(2))


@pytest.fixture
def estimator(backend: QDMIBackend) -> QDMIEstimator:
    """Create a fresh estimator for each test.

    Returns:
        An estimator with 16 shots by default.
    """
    return backend.estimator(default_precision=0.25)


def test_estimator_exact_expectations(estimator: QDMIEstimator) -> None:
    """Deterministic expectation values survive basis changes, broadcasting, and parameter binding."""
    bell = QuantumCircuit(2)
    bell.h(0)
    bell.cx(0, 1)
    theta = Parameter("theta")
    rotation = QuantumCircuit(1)
    rotation.ry(theta, 0)

    stabilizers = [SparsePauliOp(label) for label in ("II", "XX", "YY", "ZZ")]
    result = estimator.run([
        (bell, stabilizers),
        (rotation, SparsePauliOp("Z"), {theta: [0.0, np.pi]}),
        (QuantumCircuit(0), [{"": -2.5}, ""]),
    ]).result()

    np.testing.assert_allclose(result[0].data["evs"], [1, 1, -1, 1])
    np.testing.assert_allclose(result[0].data["stds"], 0, atol=1e-12)
    np.testing.assert_allclose(result[1].data["evs"], [1, -1])
    np.testing.assert_equal(result[2].data["evs"], [-2.5, 1])
    np.testing.assert_equal(result[2].data["stds"], 0)


def test_estimator_shared_registers(backend: QDMIBackend) -> None:
    """Only the appended measurements contribute to parity, even after feedback."""
    circuit = QuantumCircuit(2)
    circuit.add_bits([Clbit() for _ in range(3)])
    circuit.add_register(ClassicalRegister(bits=circuit.clbits[:2], name="a"))
    circuit.add_register(ClassicalRegister(bits=circuit.clbits[1:], name="b"))
    circuit.x(0)
    circuit.measure(0, 1)
    with circuit.if_test((circuit.cregs[1], 1)):
        circuit.x(1)
    terms = ["IZ", "ZI", "ZZ"]  # spellchecker:disable-line
    result = QDMIEstimator(backend).run([(circuit, terms)], precision=0.5).result()[0]
    np.testing.assert_equal(result.data["evs"], [-1, -1, 1])


def test_backend_constructs_estimator(backend: QDMIBackend) -> None:
    """A backend constructs an estimator that retains its identity and defaults."""
    estimator = backend.estimator(default_precision=0.125)
    qc = QuantumCircuit(1)
    op = SparsePauliOp("Z")

    assert isinstance(estimator, QDMIEstimator)
    assert estimator.backend is backend
    assert estimator.run([(qc, op)]).result()[0].metadata["shots"] == 64


def test_estimator_feedback_ensemble(estimator: QDMIEstimator) -> None:
    """Feedback produces a classical ensemble with zero target-Z mean."""
    circuit = QuantumCircuit(2, 1)
    circuit.h(0)
    circuit.measure(0, 0)
    with circuit.if_test((circuit.clbits[0], True)):
        circuit.x(1)
    result = estimator.run([(circuit, "ZI")], precision=1 / 64).result()[0]
    # Hoeffding: P(|mean| >= .1) <= 2 exp(-4096 * .1**2 / 2) < 3e-9.
    assert abs(float(result.data["evs"])) < 0.1
    assert result.metadata["shots"] == 4096
