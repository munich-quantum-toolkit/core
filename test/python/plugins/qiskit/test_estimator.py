# Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
# Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
# All rights reserved.
#
# SPDX-License-Identifier: MIT
#
# Licensed under the MIT License

"""Tests for BackendEstimatorV2."""

from __future__ import annotations

import numpy as np
import pytest
from qiskit import QuantumCircuit
from qiskit.circuit import Parameter
from qiskit.primitives import BackendEstimatorV2
from qiskit.quantum_info import SparsePauliOp

from mqt.core.plugins.qiskit import QDMIBackend
from mqt.core.qdmi import open_ddsim_device


@pytest.fixture
def backend() -> QDMIBackend:
    """Open a device for the estimator tests.

    Returns:
        A DDSIM backend with enough sites for the two-qubit circuits.
    """
    return QDMIBackend(open_ddsim_device(2))


@pytest.fixture
def estimator(backend: QDMIBackend) -> BackendEstimatorV2:
    """Create a fresh estimator for each test.

    Returns:
        An estimator with 16 shots by default.
    """
    return backend.estimator(default_precision=0.25)


def test_estimator_exact_expectations(estimator: BackendEstimatorV2) -> None:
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
    ]).result()

    np.testing.assert_allclose(result[0].data["evs"], [1, 1, -1, 1])
    np.testing.assert_allclose(result[0].data["stds"], 0, atol=1e-12)
    np.testing.assert_allclose(result[1].data["evs"], [1, -1])


def test_backend_constructs_estimator(backend: QDMIBackend) -> None:
    """A backend constructs an estimator that retains its identity and defaults."""
    estimator = backend.estimator(default_precision=0.125)
    qc = QuantumCircuit(1)
    op = SparsePauliOp("Z")

    assert isinstance(estimator, BackendEstimatorV2)
    assert estimator.backend is backend
    assert estimator.run([(qc, op)]).result()[0].metadata["shots"] == 64


def test_estimator_feedback_ensemble(estimator: BackendEstimatorV2) -> None:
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
