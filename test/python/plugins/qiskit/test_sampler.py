# Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
# Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
# All rights reserved.
#
# SPDX-License-Identifier: MIT
#
# Licensed under the MIT License

"""Tests for BackendSamplerV2."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pytest
from qiskit import QuantumCircuit
from qiskit.circuit import ClassicalRegister, Clbit, Parameter
from qiskit.primitives import BackendSamplerV2

from mqt.core.plugins.qiskit import QDMIQiskitError

if TYPE_CHECKING:
    from mqt.core.plugins.qiskit import QDMIBackend


@pytest.fixture
def sampler(ddsim_backend: QDMIBackend) -> BackendSamplerV2:
    """Return a native sampler using genuine DDSIM shots."""
    return ddsim_backend.sampler()


def test_sampler_run_parameterized_circuit(sampler: BackendSamplerV2) -> None:
    """Sampler runs a parameterized circuit."""
    theta = Parameter("theta")
    qc = QuantumCircuit(1)
    qc.ry(theta, 0)
    qc.measure_all()

    # Run with two different parameter values
    params = {theta: [[0], [np.pi]]}
    job = sampler.run([(qc, params)], shots=100)
    result = job.result()

    pub_result = result[0]
    assert pub_result.metadata["shots"] == 100

    # Shape should be (2,) because we provided 2 parameter sets
    bit_array = pub_result.data["meas"]
    assert bit_array.shape == (2,)
    assert bit_array.num_shots == 100
    assert bit_array.num_bits == 1

    assert bit_array.get_counts(0) == {"0": 100}
    assert bit_array.get_counts(1) == {"1": 100}


def test_sampler_shot_defaults(ddsim_backend: QDMIBackend) -> None:
    """Use the backend and default shots from construction unless a run overrides them."""
    sampler = ddsim_backend.sampler(default_shots=37, run_options={})
    assert isinstance(sampler, BackendSamplerV2)
    assert sampler.backend is ddsim_backend
    assert sampler.options.run_options == {}

    circuit = QuantumCircuit(1)
    circuit.measure_all()
    assert sampler.run([circuit]).result()[0].metadata["shots"] == 37
    assert sampler.run([circuit], shots=12).result()[0].metadata["shots"] == 12


def test_sampler_unmeasured_bits_and_mapping(sampler: BackendSamplerV2) -> None:
    """Measure into reordered classical destinations while preserving unmeasured zeros."""
    qc = QuantumCircuit(2)
    qc.add_register(ClassicalRegister(2, "a"), ClassicalRegister(3, "b"))
    qc.x(0)
    qc.measure(0, 3)
    qc.measure(1, 1)
    result = sampler.run([qc], shots=4).result()[0]
    assert result.data["a"].get_bitstrings() == ["00"] * 4
    assert result.data["b"].get_bitstrings() == ["010"] * 4


def test_sampler_register_views_and_broadcasts(sampler: BackendSamplerV2) -> None:
    """Read shared, reordered bits across byte boundaries in a mixed batch."""
    theta = Parameter("theta")
    qc = QuantumCircuit(3, metadata={"experiment": "shared"})
    qc.add_bits([Clbit() for _ in range(10)])
    qc.add_register(ClassicalRegister(bits=[qc.clbits[8], qc.clbits[0]], name="a"))
    qc.add_register(ClassicalRegister(bits=[qc.clbits[2], qc.clbits[8], qc.clbits[0]], name="b"))
    qc.x(0)
    qc.ry(theta, 1)
    qc.x(2)
    qc.measure([0, 1, 2], [8, 0, 9])
    ordinary = QuantumCircuit(1, 1)
    ordinary.measure(0, 0)
    result = sampler.run([ordinary, (qc, {theta: [[0], [np.pi]]}), ordinary], shots=1).result()
    assert result[0].data["c"].get_counts() == result[2].data["c"].get_counts() == {"0": 1}
    assert result[1].metadata == {"shots": 1, "circuit_metadata": qc.metadata}
    a = result[1].data["a"]
    b = result[1].data["b"]
    assert a.shape == b.shape == (2,)
    assert a.get_bitstrings(0) == ["01"]
    assert a.get_bitstrings(1) == ["11"]
    assert b.get_bitstrings(0) == ["010"]
    assert b.get_bitstrings(1) == ["110"]


def test_sampler_requires_qiskit_result_hook(ddsim_backend: QDMIBackend, monkeypatch: pytest.MonkeyPatch) -> None:
    """A Qiskit sampler that bypasses the projection must not be constructed."""
    monkeypatch.delattr(BackendSamplerV2, "_run_pubs")
    with pytest.raises(QDMIQiskitError, match="_run_pubs"):
        ddsim_backend.sampler()


def test_ddsim_sampler_joint_samples(sampler: BackendSamplerV2) -> None:
    """DDSIM preserves Bell-pair correlations across separate classical registers."""
    qc = QuantumCircuit(2)
    qc.add_register(ClassicalRegister(1, "a"), ClassicalRegister(1, "b"))
    qc.h(0)
    qc.cx(0, 1)
    qc.measure([0, 1], [0, 1])
    result = sampler.run([qc], shots=100).result()[0]
    a = result.data["a"].get_bitstrings()
    b = result.data["b"].get_bitstrings()
    assert len(a) == len(b) == 100
    assert a == b
