# Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
# Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
# All rights reserved.
#
# SPDX-License-Identifier: MIT
#
# Licensed under the MIT License

"""Backend tests using a mock QDMI device implementation."""

from __future__ import annotations

import re
import struct
from io import BytesIO
from math import pi
from types import SimpleNamespace
from typing import TYPE_CHECKING, cast
from unittest.mock import Mock

import pytest
from qiskit import qpy
from qiskit.circuit import (
    ClassicalRegister,
    Gate,
    QuantumCircuit,
)
from qiskit.circuit.library import CU3Gate, CUGate
from qiskit.quantum_info import Operator

from mqt.core.mlir import CompiledProgram, CompilerTarget, serialize_program
from mqt.core.plugins.qiskit import (
    CircuitValidationError,
    QDMIBackend,
    TranslationError,
    UnsupportedOperationError,
)
from mqt.core.plugins.qiskit.exceptions import UnsupportedDeviceError
from mqt.core.qdmi import ProgramFormat

pytestmark = pytest.mark.usefixtures("mock_device_snapshot")

if TYPE_CHECKING:
    from collections.abc import Sequence


Op = CompilerTarget.OperationCapability
MEASURE = Op("measure", 1, 0)
X = Op("x", 1, 0)
CZ = Op("cz", 2, 0)


class MockQDMIDevice:
    """Supply a compiler target and capture serialized programs."""

    @staticmethod
    def job_parameter_support() -> SimpleNamespace:
        """Return the optional parameters supported by the mock device."""
        return SimpleNamespace(seed=False, reservation_id=False)

    def __init__(
        self,
        *,
        sites: Sequence[int] = range(5),
        operations: Sequence[CompilerTarget.OperationCapability] = (
            Op("h", 1, 0),
            Op("ry", 1, 1),
            Op("rz", 1, 1),
            MEASURE,
        ),
    ) -> None:
        """Build the target from physical addresses and explicit gate signatures."""
        self.programs: list[tuple[str | bytes, ProgramFormat]] = []
        self.id = "mock.device"
        self.target = CompilerTarget(
            [CompilerTarget.Site(site) for site in sites],
            name=self.name(),
            connectivity=CompilerTarget.Connectivity.all_to_all(),
            native_operations=CompilerTarget.NativeOperations(operations),
        )

    @staticmethod
    def name() -> str:
        """Return the test device name."""
        return "Mock QDMI Device"

    @staticmethod
    def version() -> str:
        """Return the test device version."""
        return "1.0.0"

    @staticmethod
    def supported_program_formats() -> list[ProgramFormat]:
        """Return list of supported program formats."""
        return [ProgramFormat.QASM3, ProgramFormat.QASM2]


def test_backend_serialization_without_supported_formats() -> None:
    """Reject a device without a usable payload when taking its snapshot."""
    device = MockQDMIDevice(sites=[0, 1], operations=[CZ, MEASURE, X])
    device.supported_program_formats = list
    with pytest.raises(UnsupportedDeviceError, match="no supported program formats"):
        QDMIBackend(device)  # ty: ignore[invalid-argument-type]


@pytest.mark.parametrize("expected", [ProgramFormat.QASM2, ProgramFormat.QASM3])
def test_backend_qasm_serialization(expected: ProgramFormat) -> None:
    """MQT Core preserves operations in each advertised OpenQASM format."""
    circuit = QuantumCircuit(2)
    circuit.h(0)
    circuit.cx(0, 1)
    circuit.measure_all()
    device = MockQDMIDevice(sites=[0, 1], operations=[Op("h", 1, 0), Op("cx", 2, 0), MEASURE])
    device.supported_program_formats = lambda: [expected]
    submissions = device.programs
    QDMIBackend(device).run(circuit, shots=100)  # ty: ignore[invalid-argument-type]
    assert len(submissions) == 1
    program, fmt = submissions[0]
    assert fmt == expected
    assert isinstance(program, str)
    assert f"OPENQASM {2 if fmt == ProgramFormat.QASM2 else 3}" in program
    sites = ("q[0]", "q[1]") if fmt == ProgramFormat.QASM2 else ("$0", "$1")
    assert f"h {sites[0]}" in program
    assert f"cx {sites[0]},{sites[1]}" in program.replace(", ", ",")


@pytest.mark.parametrize("angle", [pi + 1e-9, 1e-12])
@pytest.mark.parametrize("program_format", [ProgramFormat.QASM2, ProgramFormat.QASM3])
def test_qasm_preserves_float_parameters(angle: float, program_format: ProgramFormat) -> None:
    """Executable serialization must not replace nearby values by constants."""
    device = MockQDMIDevice(operations=[Op("rx", 1, 1), MEASURE])
    device.supported_program_formats = lambda: [program_format]
    backend = QDMIBackend(device)  # ty: ignore[invalid-argument-type]
    circuit = QuantumCircuit(1)
    circuit.rx(angle, 0)
    program = serialize_program(circuit, target=backend.target_environment)
    assert isinstance(program, CompiledProgram)
    assert isinstance(program.payload, str)
    match = re.search(r"rx\(([^)]+)\)", program.payload)
    assert match is not None
    assert float(match[1]).hex() == float(angle).hex()


@pytest.mark.parametrize("gate", [CU3Gate(0.1, 0.2, 0.3), CUGate(0.1, 0.2, 0.3, 0.7)])
@pytest.mark.parametrize("fmt", [ProgramFormat.QASM3, ProgramFormat.QIR_BASE_STRING, ProgramFormat.QPY])
def test_controlled_u_signatures_are_distinct(
    gate: CU3Gate | CUGate, fmt: ProgramFormat, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Advertising one controlled-U signature must not enable the other."""
    device = MockQDMIDevice(sites=[0, 1], operations=[Op(gate.name, 2, len(gate.params)), MEASURE, X])
    monkeypatch.setattr(device, "supported_program_formats", lambda: [fmt])
    submissions = device.programs
    backend = QDMIBackend(device)  # ty: ignore[invalid-argument-type]
    advertised = backend.target.operation_from_name(gate.name)
    assert isinstance(advertised, type(gate))
    assert len(advertised.params) == len(gate.params)
    circuit = QuantumCircuit(2)
    circuit.append(gate, [0, 1])
    backend.run(circuit, shots=1)
    if fmt == ProgramFormat.QIR_BASE_STRING:
        payload, _ = submissions[0]
        assert isinstance(payload, str)
        call = next(line for line in payload.splitlines() if f"call void @__quantum__qis__{gate.name}__body" in line)
        values = re.findall(r"double ([^,)]+)", call)
        angles = [
            struct.unpack(">d", bytes.fromhex(value[3:]))[0] if value.startswith("f0x") else float(value)
            for value in values
        ]
        assert angles == gate.params
    elif fmt == ProgramFormat.QPY:
        payload, _ = submissions[0]
        assert isinstance(payload, bytes)
        restored = qpy.load(BytesIO(payload))[0]
        assert restored.data[0].operation.name == gate.name
        assert restored.data[0].operation.params == gate.params
    other = CUGate(0.1, 0.2, 0.3, 0.7) if gate.name == "cu3" else CU3Gate(0.1, 0.2, 0.3)
    circuit.clear()
    circuit.append(other, [0, 1])
    with pytest.raises(UnsupportedOperationError, match=r"backend\.compile"):
        backend.run(circuit, shots=1)


@pytest.mark.parametrize("program_format", [ProgramFormat.QASM2, ProgramFormat.QASM3, ProgramFormat.QPY])
def test_native_serialization_rejects_invalid_native_placements_before_submitting_batch(
    monkeypatch: pytest.MonkeyPatch, program_format: ProgramFormat
) -> None:
    """Validate the whole batch against ordered native pairs before submission."""
    device = MockQDMIDevice(sites=[0, 1], operations=[Op("cx", 2, 0, [[0, 1]]), MEASURE, X])
    monkeypatch.setattr(device, "supported_program_formats", lambda: [program_format])
    submissions = device.programs
    backend = QDMIBackend(device)  # ty: ignore[invalid-argument-type] Device boundary double.
    valid = QuantumCircuit(2)
    valid.cx(0, 1)
    valid.measure_all()
    invalid = QuantumCircuit(2)
    invalid.cx(1, 0)
    invalid.measure_all()

    with pytest.raises(UnsupportedOperationError, match=r"backend\.compile"):
        backend.run([valid, invalid], shots=2)
    assert not submissions
    backend.run(valid, shots=2)
    assert len(submissions) == 1


def test_native_sparse_site_addresses() -> None:
    """Keep physical addresses and allow idle wires outside the device."""
    device = MockQDMIDevice(sites=[0, 2], operations=[Op("measure", 1, 0, [[0], [2]]), X])
    submissions = device.programs
    backend = QDMIBackend(device)  # ty: ignore[invalid-argument-type] Device boundary double.
    circuit = QuantumCircuit(7, 1)
    circuit.measure(2, 0)
    assert backend.target.num_qubits == 3
    backend.run(circuit, shots=1)
    circuit.measure(1, 0)
    with pytest.raises(UnsupportedOperationError, match=r"backend\.compile"):
        backend.run(circuit, shots=1)
    circuit.data.pop()
    circuit.barrier(6)
    with pytest.raises(UnsupportedOperationError, match="target does not contain physical site 6"):
        backend.run(circuit, shots=1)
    assert len(submissions) == 1


@pytest.mark.parametrize("program_format", [ProgramFormat.QASM2, ProgramFormat.QASM3, ProgramFormat.QPY])
def test_builtin_preflight_maps_control_flow_operands(
    monkeypatch: pytest.MonkeyPatch, program_format: ProgramFormat
) -> None:
    """Validate block-local operands against their enclosing native qubits."""
    device = MockQDMIDevice(sites=[0, 1, 2], operations=[Op("cx", 2, 0, [[2, 0]]), MEASURE, X])
    monkeypatch.setattr(device, "supported_program_formats", lambda: [program_format])
    submissions = device.programs
    backend = QDMIBackend(device)  # ty: ignore[invalid-argument-type] Device boundary double.
    body = QuantumCircuit(2)
    body.cx(0, 1)
    circuit = QuantumCircuit(3, 1)
    # A measured condition keeps the branch live through native cleanup.
    circuit.measure(1, 0)
    circuit.if_else((circuit.clbits[0], True), body, QuantumCircuit(2), [2, 0], [])
    backend.run(circuit, shots=2)
    assert len(submissions) == 1

    invalid = QuantumCircuit(3, 1)
    invalid.measure(1, 0)
    invalid.if_else((invalid.clbits[0], True), body, QuantumCircuit(2), [0, 2], [])
    with pytest.raises(UnsupportedOperationError, match=r"backend\.compile"):
        backend.run(invalid, shots=2)
    assert len(submissions) == 1


def test_backend_submits_qpy(monkeypatch: pytest.MonkeyPatch) -> None:
    """QPY submission preserves the circuit and metadata within the version cap."""
    qc = QuantumCircuit(2)
    qc.cz(0, 1)
    qc.measure_all()
    qc.metadata = {"experiment": "QPY submission"}

    device = MockQDMIDevice(sites=[0, 1], operations=[CZ, MEASURE, X])
    monkeypatch.setattr(device, "supported_program_formats", lambda: [ProgramFormat.QPY])
    submissions = device.programs
    backend = QDMIBackend(device)  # ty: ignore[invalid-argument-type]

    backend.run(qc, shots=2)
    assert len(submissions) == 1
    payload, fmt = submissions[0]
    assert fmt == ProgramFormat.QPY
    assert isinstance(payload, bytes)
    assert qpy.get_qpy_version(BytesIO(payload)) == 17
    restored = qpy.load(BytesIO(payload))
    assert len(restored) == 1
    assert Operator(cast("QuantumCircuit", restored[0].remove_final_measurements(inplace=False))).equiv(
        Operator(cast("QuantumCircuit", qc.remove_final_measurements(inplace=False)))
    )
    assert restored[0].count_ops()["measure"] == 2


def test_backend_qpy_serialization_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    """QPY failures are reported as translation errors without submitting a job."""
    circuit = QuantumCircuit(1)
    circuit.x(0)
    monkeypatch.setattr(qpy, "dump", Mock(side_effect=RuntimeError("QPY encoding failed")))
    device = MockQDMIDevice(sites=[0], operations=[X, MEASURE])
    monkeypatch.setattr(device, "supported_program_formats", lambda: [ProgramFormat.QPY])
    submissions = device.programs
    backend = QDMIBackend(device)  # ty: ignore[invalid-argument-type] Device boundary double.
    with pytest.raises(TranslationError, match="Failed to serialize circuit") as error:
        backend.run(circuit, shots=2)
    assert isinstance(error.value.__cause__, RuntimeError)
    assert "QPY encoding failed" in str(error.value.__cause__)
    assert not submissions


def test_backend_validation_uses_inverse_mapping() -> None:
    """Qiskit's R gate is accepted for the device spelling PRX."""
    backend = QDMIBackend(MockQDMIDevice(sites=[0, 1], operations=[Op("prx", 1, 2), CZ, MEASURE]))  # ty: ignore[invalid-argument-type]
    circuit = QuantumCircuit(2)
    circuit.r(1.5708, 0.0, 0)
    circuit.cz(0, 1)
    circuit.measure_all()
    backend.run(circuit, shots=100)
    assert backend.last_job is not None


def test_declared_options_without_encoding_are_rejected() -> None:
    """A subclass must implement encoding for every additional declared option."""
    device = MockQDMIDevice(sites=[0])
    backend = QDMIBackend(device)  # ty: ignore[invalid-argument-type]
    backend.options.update_options(unmapped=True)
    with pytest.raises(CircuitValidationError, match="unmapped"):
        backend.run(QuantumCircuit(1))


def test_qasm3_rejects_empty_register_before_submission() -> None:
    """The compiler's root-register limits are enforced before creating a job."""
    device = MockQDMIDevice(sites=[0], operations=[MEASURE, X])
    submissions = device.programs
    backend = QDMIBackend(device)  # ty: ignore[invalid-argument-type] Device boundary double.
    circuit = QuantumCircuit(1)
    circuit.add_register(ClassicalRegister(0, "empty"))
    with pytest.raises(TranslationError, match="does not support empty classical registers"):
        backend.run(circuit)
    assert not submissions


def test_native_opaque_gate_validation() -> None:
    """An opaque native gate remains usable without a Qiskit transpilation mapping."""
    device = MockQDMIDevice(sites=[0, 1], operations=[Op("hop", 2, 0), MEASURE, X])
    submissions = device.programs
    backend = QDMIBackend(device)  # ty: ignore[invalid-argument-type] Device boundary double.
    assert "hop" in backend.target.operation_names
    circuit = QuantumCircuit(2)
    circuit.append(Gate("hop", 2, []), [0, 1])
    backend.run(circuit, shots=1)
    assert len(submissions) == 1
