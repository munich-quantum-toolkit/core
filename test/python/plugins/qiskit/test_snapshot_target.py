# Copyright (c) 2023 - 2027 Chair for Design Automation, TUM
# Copyright (c) 2025 - 2027 Munich Quantum Software Company GmbH
# All rights reserved.
#
# SPDX-License-Identifier: MIT
#
# Licensed under the MIT License

"""Qiskit projections of the shared immutable compiler target."""

from __future__ import annotations

import json
from copy import deepcopy
from io import BytesIO
from types import SimpleNamespace

import numpy as np
import pytest
from qiskit import qpy, transpile
from qiskit.circuit import AnnotatedOperation, ControlModifier, Gate, Measure, Parameter, QuantumCircuit
from qiskit.circuit.library import C3SXGate, CU3Gate, CXGate, MCPhaseGate, RZGate, U1Gate
from qiskit.quantum_info import Operator
from qiskit.transpiler import InstructionProperties, QubitProperties, Target

from mqt.core.mlir import (
    CompilerTarget,
    PayloadFormat,
    PayloadSpecification,
    ProgramCapability,
    ProgramConstraint,
    QCProgram,
    TargetEnvironment,
    compile_program,
    serialize_program,
)
from mqt.core.plugins.qiskit import QDMIBackend
from mqt.core.plugins.qiskit.exceptions import UnsupportedDeviceError, UnsupportedOperationError
from mqt.core.qdmi import ProgramFormat, open_ddsim_device
from mqt.core.qdmi.builtin_driver import open_device


def backend_for_snapshot(
    monkeypatch: pytest.MonkeyPatch, target: CompilerTarget, payload: PayloadSpecification | None = None
) -> QDMIBackend:
    """Construct a backend from a prepared snapshot without another device query.

    Returns:
        A backend using the supplied target and payload contract.
    """
    environment = TargetEnvironment(target, payload or PayloadSpecification.from_program_format(ProgramFormat.QASM3))
    monkeypatch.setattr(
        "mqt.core.plugins.qiskit.backend.Context", lambda _device: SimpleNamespace(environment=environment)
    )
    device = SimpleNamespace(
        name=lambda: "snapshot",
        version=lambda: "1.0",
        job_parameter_support=lambda: SimpleNamespace(seed=False, reservation_id=False),
    )
    return QDMIBackend(device)  # ty: ignore[invalid-argument-type] Prepared snapshot fixture.


def serialize_native(target: CompilerTarget, circuit: QuantumCircuit, fmt: ProgramFormat = ProgramFormat.QASM3) -> str:
    """Return the native text payload for a prepared snapshot."""
    payload = serialize_program(
        circuit, target=TargetEnvironment(target, PayloadSpecification.from_program_format(fmt))
    ).payload
    assert isinstance(payload, str)
    return payload


def assert_native_round_trip(target: CompilerTarget, circuit: QuantumCircuit) -> None:
    """Compare native OpenQASM and QIR with the original circuit, including its phase."""
    expected = Operator(circuit).data
    for restored in (
        QCProgram.from_openqasm_str(serialize_native(target, circuit)),
        QCProgram.from_qir(serialize_native(target, circuit, ProgramFormat.QIR_ADAPTIVE_STRING)),
    ):
        np.testing.assert_allclose(Operator(restored.to_qiskit()).data, expected, atol=1e-12, rtol=0)


def test_snapshot_properties_variants_and_opaque_operations(monkeypatch: pytest.MonkeyPatch) -> None:
    """Calibration, aliases, constraints and physical holes survive projection."""
    capability = CompilerTarget.OperationCapability
    site_tuple = CompilerTarget.SiteTuple
    target = CompilerTarget(
        [CompilerTarget.Site(5), CompilerTarget.Site(1, t1=100), CompilerTarget.Site(2, t2=200)],
        connectivity=CompilerTarget.Connectivity.all_to_all(),
        native_operations=CompilerTarget.NativeOperations([
            capability("prx", 1, 2, [[1], [2]]),
            capability("gphase", 0, 1),
            capability("measure", 1, 0, [[1], [2], [5]]),
            capability("mcx", CompilerTarget.OperationArity.variadic(2), 0),
            capability("native_family", CompilerTarget.OperationArity.variadic(1), 0),
            capability("rzz", 2, 1, [site_tuple([1, 2], duration=20, fidelity=0.99)], fixed_parameters=[0.5]),
            capability("rzz", 2, 1, [[2, 1]], fixed_parameters=[0.8]),
            capability("custom_native", 2, 1, [[1, 2]], parameter_bounds=[(-1.0, 1.0)]),
            capability("custom_native", 1, 1, [[1]], parameter_bounds=[(-1.0, 1.0)]),
        ]),
        duration_unit=CompilerTarget.DurationUnit("ns", 2.0),
    )
    backend = backend_for_snapshot(monkeypatch, target)
    assert set(backend.target["global_phase"]) == {None}
    assert backend.num_qubits == 3
    assert set(backend.target["r"]) == {(1,), (2,)}
    assert backend.target["rzz"][1, 2].duration == pytest.approx(40e-9)
    assert backend.target["rzz"][1, 2].error == pytest.approx(0.01)
    coherence = backend.target.qubit_properties
    assert coherence is not None
    assert coherence[1].t1 == pytest.approx(200e-9)
    assert coherence[0].t1 is None
    assert coherence[0].t2 is None
    assert coherence[2].t2 == pytest.approx(400e-9)
    assert backend.coupling_map is None
    circuit = QuantumCircuit(3)
    circuit.rzz(0.8, 2, 1)
    circuit.append(Gate("prx", 1, [0.5, 0.25]), [1])
    circuit.append(Gate("custom_native", 2, [0.2]), [1, 2])
    assert "native_family" not in backend.target.operation_names
    circuit.append(Gate("native_family", 2, []), [1, 2])
    serialize_native(target, circuit)
    single = QuantumCircuit(3)
    single.append(Gate("custom_native", 1, [0.2]), [1])
    serialize_native(target, single)
    circuit.append(Gate("custom_native", 2, [2.0]), [1, 2])
    with pytest.raises(UnsupportedOperationError, match="custom_native"):
        backend.run(circuit)


def test_device_target_without_execution_format() -> None:
    """A hardware-only QDMI device provides a transpiler target without a backend."""
    device = open_device("mqt.sc.default")
    snapshot = CompilerTarget.from_device(device)
    target = snapshot.to_qiskit()
    assert target.description == snapshot.name
    assert target.num_qubits == device.qubits_num()
    assert set(target.operation_names) == {"r", "cz", "measure"}
    circuit = QuantumCircuit(2)
    circuit.h(0)
    circuit.cx(0, 1)
    assert transpile(circuit, target=target, optimization_level=0).count_ops().keys() <= target.operation_names


def test_global_operations_respect_topology() -> None:
    """Global operations apply only on physical sites and connected pairs."""
    capability = CompilerTarget.OperationCapability
    snapshot = CompilerTarget(
        [CompilerTarget.Site(i) for i in (0, 2, 3)],
        connectivity=CompilerTarget.Connectivity([(0, 2), (2, 3)]),
        native_operations=CompilerTarget.NativeOperations([
            capability("x", 1, 0),
            capability("cx", 2, 0, fidelity=0.9),
        ]),
    )
    target = snapshot.to_qiskit()
    assert target.num_qubits == 4
    assert set(target["x"]) == {(0,), (2,), (3,)}
    assert set(target["cx"]) == {(0, 2), (2, 0), (2, 3), (3, 2)}
    circuit = QuantumCircuit(2)
    circuit.cx(0, 1)
    routed = transpile(circuit, target=target, initial_layout=[0, 2], optimization_level=0)
    assert [routed.find_bit(q).index for q in routed.data[0].qubits] == [0, 2]
    target["cx"][0, 2].error = 0.5
    assert target["cx"][2, 0].error == pytest.approx(0.1)
    assert snapshot.to_qiskit()["cx"][0, 2].error == pytest.approx(0.1)


@pytest.mark.parametrize("explicit_first", [False, True])
def test_variadic_controls_respect_couplings(*, explicit_first: bool) -> None:
    """Derived controls fill gaps without replacing a named gate's calibration."""
    variadic = CompilerTarget.OperationCapability("x", CompilerTarget.OperationArity.variadic(1), 0, fidelity=0.99)
    cx = CompilerTarget.OperationCapability("cx", 2, 0, [[0, 1]], duration=70, fidelity=0.98)
    target = CompilerTarget(
        3,
        connectivity=CompilerTarget.Connectivity([(0, 1), (1, 2)]),
        native_operations=CompilerTarget.NativeOperations([cx, variadic] if explicit_first else [variadic, cx]),
        duration_unit=CompilerTarget.DurationUnit("ns", 1.0),
    ).to_qiskit()
    assert target["cx"][0, 1].error == pytest.approx(0.02)
    assert target.durations().get("cx", [0, 1], unit="s") == pytest.approx(70e-9)
    assert target.instruction_supported("cx", (1, 0))
    assert not target.instruction_supported("cx", (0, 2))
    assert "mcx" not in target.operation_names
    target["x"][None].error = 0.1
    assert target["cx"][1, 0].error == pytest.approx(0.01)
    assert target["ccx"][None].error == pytest.approx(0.01)


def test_named_and_variadic_controls() -> None:
    """Keep named calibrations and the target's spelling for variadic controls."""
    capability = CompilerTarget.OperationCapability
    snapshot = CompilerTarget(
        5,
        connectivity=CompilerTarget.Connectivity.all_to_all(),
        native_operations=CompilerTarget.NativeOperations([
            capability("x", CompilerTarget.OperationArity.variadic(1), 0, duration=30, fidelity=0.99),
            capability("cx", 2, 0, fidelity=0.98),
            capability("ccx", 3, 0, fidelity=0.97),
            capability("mcx", 4, 0),
            capability("phase", CompilerTarget.OperationArity.variadic(1), 1),
        ]),
        duration_unit=CompilerTarget.DurationUnit("ns", 1.0),
    )
    target = snapshot.to_qiskit()
    assert set(target["cx"]) == {None}
    assert target["cx"][None].error == pytest.approx(0.02)
    assert target["ccx"][None].error == pytest.approx(0.03)
    circuit = QuantumCircuit(5)
    circuit.mcx([0, 1, 2, 3], 4)
    serialize_native(snapshot, transpile(circuit, target=target, optimization_level=0))
    circuit.mcp(0.3, [0, 1, 2], 3)
    qir = serialize_native(snapshot, circuit, ProgramFormat.QIR_ADAPTIVE_STRING)
    assert "call void @__quantum__qis__phase__ctl(" in qir


def test_timed_all_to_all_operation() -> None:
    """Qiskit can schedule every ordered pair without a global duration key."""
    target = CompilerTarget(
        3,
        connectivity=CompilerTarget.Connectivity.all_to_all(),
        native_operations=CompilerTarget.NativeOperations([
            CompilerTarget.OperationCapability("cz", 2, 0, duration=20)
        ]),
        duration_unit=CompilerTarget.DurationUnit("ns", 1.0),
    ).to_qiskit()
    assert len(target["cz"]) == 6
    assert target.durations().get("cz", [1, 0], unit="s") == pytest.approx(20e-9)


def test_export_requires_device_and_native_operations() -> None:
    """Qiskit export requires a physical width and a concrete instruction set."""
    operations = CompilerTarget.NativeOperations([CompilerTarget.OperationCapability("x", 1, 0)])
    with pytest.raises(ValueError, match="device sites"):
        CompilerTarget.for_gate_set(operations).to_qiskit()
    unrestricted = CompilerTarget(
        2,
        connectivity=CompilerTarget.Connectivity.all_to_all(),
        native_operations=CompilerTarget.NativeOperations.unrestricted(),
    )
    with pytest.raises(ValueError, match="explicit native operations"):
        unrestricted.to_qiskit()


@pytest.mark.parametrize(
    ("operation", "message"),
    [
        (CompilerTarget.OperationCapability("gphase", 0, 1, duration=4), "zero-qubit"),
        (CompilerTarget.OperationCapability("ccx", 3, 0, duration=20), "higher-arity"),
        (CompilerTarget.OperationCapability("rx", 1, 0), "signature"),
        (
            CompilerTarget.OperationCapability("native_family", CompilerTarget.OperationArity.variadic(1), 0),
            "variadic operation 'native_family'",
        ),
    ],
)
def test_unrepresentable_operation(operation: CompilerTarget.OperationCapability, message: str) -> None:
    """Reject operations that Qiskit cannot safely represent in a transpiler target."""
    snapshot = CompilerTarget(
        3,
        connectivity=CompilerTarget.Connectivity.all_to_all(),
        native_operations=CompilerTarget.NativeOperations([operation]),
        duration_unit=CompilerTarget.DurationUnit("ns", 1.0),
    )
    with pytest.raises(ValueError, match=message):
        snapshot.to_qiskit()


def test_qiskit_calibration_round_trip() -> None:
    """Preserve global and directed calibrations and site coherence through a device snapshot."""
    source = Target(
        num_qubits=3,
        qubit_properties=[QubitProperties(t1=37e-6), QubitProperties(t1=0.0, t2=41e-6), QubitProperties()],
    )
    source.add_instruction(Measure())
    source.add_instruction(
        RZGate(Parameter("theta")),
        {None: InstructionProperties(duration=0.0, error=0.0), (2,): InstructionProperties(error=0.125)},
    )
    source.add_instruction(
        CXGate(),
        {
            (1, 0): InstructionProperties(duration=321e-9, error=0.03),
            (1, 2): InstructionProperties(duration=float("inf")),
        },
    )
    snapshot = CompilerTarget.from_qiskit(source)
    source.update_instruction_properties("cx", (1, 0), InstructionProperties())
    unit = snapshot.duration_unit
    assert unit is not None
    assert (unit.unit, unit.scale_factor) == ("ps", 1.0)
    assert [(site.t1, site.t2) for site in snapshot.sites] == [(37_000_000, None), (None, 41_000_000), (None, None)]
    cx = next(op for op in snapshot.operations if op.name == "cx")
    assert [(pair.sites, pair.duration, pair.fidelity) for pair in cx.site_tuples] == [
        ([1, 0], 321_000, 0.97),
        ([1, 2], None, None),
    ]

    restored = snapshot.to_qiskit()
    coherence = restored.qubit_properties
    assert coherence is not None
    assert [site.t1 for site in coherence] == [pytest.approx(37e-6), None, None]
    assert [site.t2 for site in coherence] == [None, pytest.approx(41e-6), None]
    assert set(restored["rz"]) == {(0,), (1,), (2,)}
    assert (restored["rz"][0,].duration, restored["rz"][0,].error) == (0.0, 0.0)
    assert (restored["rz"][2,].duration, restored["rz"][2,].error) == (None, 0.125)
    assert set(restored["cx"]) == {(1, 0), (1, 2)}
    assert restored["cx"][1, 0].duration == pytest.approx(321e-9)
    assert restored["cx"][1, 0].error == pytest.approx(0.03)
    assert restored["cx"][1, 2] is None


def test_snapshot_star_target_requires_compiler(monkeypatch: pytest.MonkeyPatch) -> None:
    """Resonators never become Qiskit placement sites or native two-qubit edges."""
    capability = CompilerTarget.OperationCapability
    target = CompilerTarget(
        [CompilerTarget.Site(0), CompilerTarget.Site(1, t2=100), CompilerTarget.Site(2)],
        connectivity=CompilerTarget.Connectivity([(0, 1), (2, 1)]),
        native_operations=CompilerTarget.NativeOperations([
            capability("r", 1, 2, [[0], [2]]),
            capability("measure", 1, 0, [[0], [2]]),
            capability("move", 2, 0, [[0, 1], [2, 1]]),
            capability("cz", 2, 0, [[0, 1], [2, 1]]),
        ]),
        duration_unit=CompilerTarget.DurationUnit("ns", 1.0),
    )
    backend = backend_for_snapshot(monkeypatch, target)
    assert {"r", "measure", "barrier"} <= backend.target.operation_names
    assert not {"cz", "move"} & backend.target.operation_names
    assert backend.target.qubit_properties is None
    circuit = QuantumCircuit(3)
    circuit.cz(0, 2)
    with pytest.raises(UnsupportedOperationError, match=r"backend\.compile"):
        backend.run(circuit)


def test_snapshot_global_operations_stay_global(monkeypatch: pytest.MonkeyPatch) -> None:
    """Wide all-to-all devices retain global support without enumerating pairs."""
    capability = CompilerTarget.OperationCapability
    target = CompilerTarget(
        65535,
        connectivity=CompilerTarget.Connectivity.all_to_all(),
        native_operations=CompilerTarget.NativeOperations([
            capability("x", CompilerTarget.OperationArity.variadic(1), 0),
            capability("measure", 1, 0),
        ]),
    )
    backend = backend_for_snapshot(monkeypatch, target)
    assert backend.target["cx"] == {None: backend.target["cx"][None]}
    assert {"x", "cx", "ccx", "mcx"} <= backend.target.operation_names
    assert backend.coupling_map is None
    assert backend.num_qubits == 65535
    assert backend.target.qubit_properties is None


def test_snapshot_width_exceeds_qiskit_range(monkeypatch: pytest.MonkeyPatch) -> None:
    """The largest site ID plus one must fit in Qiskit's qubit count."""
    capability = CompilerTarget.OperationCapability
    snapshot = CompilerTarget(
        [CompilerTarget.Site(0), CompilerTarget.Site(2**32 - 1)],
        connectivity=CompilerTarget.Connectivity.all_to_all(),
        native_operations=CompilerTarget.NativeOperations([capability("x", 1, 0), capability("measure", 1, 0)]),
    )
    with pytest.raises(ValueError, match="qubit count"):
        snapshot.to_qiskit()
    with pytest.raises(UnsupportedDeviceError, match="qubit count"):
        backend_for_snapshot(monkeypatch, snapshot)


def test_snapshot_without_placeable_sites_is_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    """Measurement alone does not make a site computational."""
    target = CompilerTarget(
        1,
        connectivity=CompilerTarget.Connectivity.all_to_all(),
        native_operations=CompilerTarget.NativeOperations([CompilerTarget.OperationCapability("measure", 1, 0)]),
    )
    with pytest.raises(UnsupportedDeviceError, match="no sites"):
        backend_for_snapshot(monkeypatch, target)


@pytest.mark.parametrize("declared", [False, True])
def test_snapshot_control_flow_uses_payload_capabilities(monkeypatch: pytest.MonkeyPatch, *, declared: bool) -> None:
    """Only usable payload capabilities appear in the transpiler target."""
    target = CompilerTarget(
        1,
        connectivity=CompilerTarget.Connectivity.all_to_all(),
        native_operations=CompilerTarget.NativeOperations([
            CompilerTarget.OperationCapability("x", 1, 0),
            CompilerTarget.OperationCapability("measure", 1, 0),
        ]),
    )
    payload = PayloadSpecification(
        PayloadFormat("openqasm", version="3.0"),
        [
            ProgramCapability(ProgramCapability.FORWARD_BRANCHING, value=0 if declared else 1),
            ProgramCapability(ProgramCapability.CLASSICAL_ASSIGNMENT, value=1),
            ProgramCapability(
                ProgramCapability.COUNTED_ITERATION,
                constraints=[ProgramConstraint(ProgramConstraint.MAX_NESTING_DEPTH, 0)],
            ),
        ],
        optional_capabilities_known=True,
    )
    backend = backend_for_snapshot(monkeypatch, target, payload)
    assert ("if_else" in backend.target.operation_names) is declared
    assert "store" not in backend.target.operation_names
    assert not {"while_loop", "for_loop", "switch_case"} & backend.target.operation_names


def test_snapshot_fixed_mcx_keeps_its_arity(monkeypatch: pytest.MonkeyPatch) -> None:
    """A fixed native MCX does not advertise arbitrary control counts."""
    capability = CompilerTarget.OperationCapability
    target = CompilerTarget(
        4,
        connectivity=CompilerTarget.Connectivity.all_to_all(),
        native_operations=CompilerTarget.NativeOperations([
            capability("x", 1, 0),
            capability("measure", 1, 0),
            capability("mcx", 3, 0),
        ]),
    )
    backend = backend_for_snapshot(monkeypatch, target)
    circuit = QuantumCircuit(4)
    circuit.append(Gate("mcx", 3, []), [0, 1, 2])
    serialize_native(target, circuit)
    circuit = QuantumCircuit(4)
    circuit.append(Gate("mcx", 4, []), [0, 1, 2, 3])
    with pytest.raises(UnsupportedOperationError, match="mcx"):
        backend.run(circuit)


def test_device_snapshot_retains_opaque_native_gates(monkeypatch: pytest.MonkeyPatch) -> None:
    """Real QDMI descriptors preserve provider gates and exact ordered placements."""
    signatures = [("gpi", 1, [0]), ("gpi2", 1, [1]), ("ms", 3, [0, 1]), ("xy", 1, [1, 0]), ("custom_native", 0, [0])]
    config = {
        "schema-version": 1,
        "name": "Opaque native gates",
        "numQubits": 2,
        "durationUnit": {"unit": "ns", "scaleFactor": 1},
        "qubitProperties": {"defaults": {}, "overrides": []},
        "couplings": [[0, 1], [1, 0]],
        "operations": [
            {"name": name, "numQubits": len(sites), "numParameters": parameters, "sites": [sites]}
            for name, parameters, sites in signatures
        ]
        + [
            {"name": "measure", "numQubits": 1, "numParameters": 0},
            {"name": "x", "numQubits": 1, "numParameters": 0},
        ],
    }
    device = open_device("mqt.sc.default", device_config=json.dumps(config))
    target = CompilerTarget.from_device(device)
    backend = backend_for_snapshot(monkeypatch, target)
    circuit = QuantumCircuit(2)
    for name, _, sites in signatures:
        assert name in backend.target.operation_names
        assert set(backend.target[name]) == {tuple(sites)}
        circuit.append(backend.target.operation_from_name(name), sites)
    circuit.assign_parameters([0.25] * circuit.num_parameters, inplace=True)
    payload = serialize_native(target, circuit)
    assert "gpi(0.25) $0;" in payload
    assert "ms(0.25, 0.25, 0.25) $0, $1;" in payload
    assert "xy(0.25) $1, $0;" in payload
    assert "custom_native $0;" in payload
    qir = serialize_program(
        circuit,
        target=TargetEnvironment(target, PayloadSpecification.from_program_format(ProgramFormat.QIR_BASE_STRING)),
    )
    assert isinstance(qir.payload, str)
    assert "declare void @__quantum__qis__gpi__body(double, ptr)" in qir.payload
    circuit.append(Gate("ms", 2, [0.25] * 3), [1, 0])
    with pytest.raises(UnsupportedOperationError, match="ms"):
        backend.run(circuit)


@pytest.mark.parametrize(("native", "name"), [("rx", "rx"), ("phaseshift", "p")])
def test_round_trip_fixed_angles(native: str, name: str) -> None:
    """Generated target keys select an angle without renaming the circuit gate."""
    op = CompilerTarget.OperationCapability
    hardware = CompilerTarget(
        1,
        connectivity=CompilerTarget.Connectivity.all_to_all(),
        native_operations=CompilerTarget.NativeOperations([
            op(native, 1, 1, fixed_parameters=[np.pi]),
            op(native, 1, 1, fixed_parameters=[np.pi / 2]),
            op("rz", 1, 1),
            op("sx", 1, 0),
            op("measure", 1, 0),
            op("gphase", 0, 1),
        ]),
    )
    target = hardware.to_qiskit()
    key = f"{name}_1"
    assert target.operation_from_name(key).params == [np.pi / 2]
    source = QuantumCircuit(1, global_phase=0.25)
    if name == "rx":
        source.rx(np.pi / 2, 0)
    else:
        source.p(np.pi / 2, 0)
    restored = TargetEnvironment.from_qiskit(deepcopy(target), strict=True)
    compiled = compile_program(source, target=restored, include_output_layout=False)
    assert compiled.count_ops() == {name: 1}
    qasm = TargetEnvironment(hardware, PayloadSpecification.from_program_format(ProgramFormat.QASM3))
    assert serialize_program(compiled, target=qasm).payload == serialize_program(source, target=qasm).payload

    binary = TargetEnvironment(hardware, PayloadSpecification.from_program_format(ProgramFormat.QPY))
    payload = serialize_program(compiled, target=binary).payload
    assert isinstance(payload, bytes)
    (decoded,) = qpy.load(BytesIO(payload))
    assert decoded.count_ops() == {native: 1}
    np.testing.assert_allclose(Operator(decoded).data, Operator(source).data, atol=1e-12)

    # The same gate and key can be an explicit naming choice on another target.
    gate = target.operation_from_name(key)
    explicit = Target(num_qubits=1)
    explicit.add_instruction(gate, name=key)
    assert {op.name for op in CompilerTarget.from_qiskit(explicit).operations} == {key, "gphase"}
    target.add_instruction(gate, name="quarter_turn")
    assert "quarter_turn" in {op.name for op in CompilerTarget.from_qiskit(target).operations}


def test_fixed_rx_calibration() -> None:
    """Emit the exact quarter turn advertised by the device."""
    angle = float(np.nextafter(np.pi / 2, 0))
    operation = CompilerTarget.OperationCapability
    hardware = CompilerTarget(
        1,
        connectivity=CompilerTarget.Connectivity.all_to_all(),
        native_operations=CompilerTarget.NativeOperations([
            operation("rx", 1, 1, fixed_parameters=[angle]),
            operation("rz", 1, 1),
            operation("measure", 1, 0),
        ]),
    )
    target = hardware.to_qiskit()
    source = QuantumCircuit(1)
    source.sx(0)
    compiled = compile_program(source, target=TargetEnvironment.from_qiskit(target, strict=True))
    assert [item.operation.params for item in compiled if item.name == "rx"] == [[angle]]


def test_projected_variant_sites(monkeypatch: pytest.MonkeyPatch) -> None:
    """A filtered backend and the full target can assign different keys to the same angle."""
    op = CompilerTarget.OperationCapability
    hardware = CompilerTarget(
        3,
        connectivity=CompilerTarget.Connectivity.all_to_all(),
        native_operations=CompilerTarget.NativeOperations([
            *(op("rx", 1, 1, [[i]], fixed_parameters=[angle]) for i, angle in enumerate([0.1, 0.2, 0.3])),
            op("rx", 1, 1, [[2]], fixed_parameters=[0.2]),
            op("rx_1", 1, 0, canonical_name="h"),
            op("measure", 1, 0, [[1], [2]]),
            op("cx", 2, 0),
        ]),
    )
    backend = backend_for_snapshot(monkeypatch, hardware)
    for target, key, count in ((hardware.to_qiskit(), "rx_3", 3), (backend.target, "rx_2", 2)):
        assert target.instruction_supported(key, (2,), parameters=[0.3])
        restored = CompilerTarget.from_qiskit(target)
        assert restored.supports_operation("rx", 1, 1, parameters=[0.3], sites=[2])
        assert not restored.supports_operation("rx", 1, 1, parameters=[0.3], sites=[1])
        assert [gate.name for gate in restored.operations if gate.canonical_name == "rx"] == ["rx"] * count


def test_snapshot_variant_names_preserve_native_names(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fixed-parameter variants cannot shadow a device's real native gate."""
    capability = CompilerTarget.OperationCapability
    target = CompilerTarget(
        2,
        connectivity=CompilerTarget.Connectivity([(0, 1)]),
        native_operations=CompilerTarget.NativeOperations([
            capability("x", 1, 0),
            capability("measure", 1, 0),
            capability("rx", 1, 1, [[0]], fixed_parameters=[0.5]),
            capability("rx", 1, 1, [[1]], fixed_parameters=[0.8]),
            capability("rx_1", 1, 0, [[0]]),
            capability("rx", 1, 1, [[1]]),
            capability("cx", 2, 0, [[0, 1]]),
            capability("barrier", CompilerTarget.OperationArity.variadic(1), 0),
            capability("h", 2, 0, [[0, 1]]),
            capability("zz", 2, 0, [[0, 1]]),
        ]),
    )
    backend = backend_for_snapshot(monkeypatch, target)
    assert backend.target.instruction_supported("rx", (1,), parameters=[0.37])
    assert backend.target.operation_from_name("rx_1").params == []
    assert backend.target.operation_from_name("h").num_qubits == 2
    assert backend.target.operation_from_name("rzz").params == []
    assert "barrier" in backend.target.operation_names
    circuit = QuantumCircuit(2)
    circuit.rx(0.5, 0)
    circuit.rx(0.8, 1)
    circuit.append(Gate("rx_1", 1, []), [0])
    circuit.append(Gate("zz", 2, []), [0, 1])
    assert "zz $0, $1;" in serialize_native(target, circuit)
    coupling = backend.coupling_map
    assert coupling is not None
    assert set(coupling.get_edges()) == {(0, 1)}


@pytest.mark.parametrize(("unit", "scale"), [("dt", 1.0), ("Qs", 1e278)])
def test_snapshot_projects_only_physical_durations(monkeypatch: pytest.MonkeyPatch, unit: str, scale: float) -> None:
    """Keep representable timings and omit unknown or overflowing durations."""
    capability = CompilerTarget.OperationCapability
    target = CompilerTarget(
        [CompilerTarget.Site(0, t1=10, t2=1)],
        connectivity=CompilerTarget.Connectivity.all_to_all(),
        native_operations=CompilerTarget.NativeOperations([
            capability("x", 1, 0, [CompilerTarget.SiteTuple([0], duration=20, fidelity=0.99)]),
            capability("measure", 1, 0, duration=0),
        ]),
        duration_unit=CompilerTarget.DurationUnit(unit, scale),
    )
    projected = backend_for_snapshot(monkeypatch, target).target
    properties = projected["x"][0,]
    assert properties.duration is None
    assert properties.error == pytest.approx(0.01)
    coherence = projected.qubit_properties
    if unit == "Qs":
        assert coherence is not None
        assert coherence[0].t1 is None
        assert coherence[0].t2 == pytest.approx(1e308)
        assert projected["measure"][0,].duration == pytest.approx(0.0, abs=0.0)
    else:
        assert coherence is None


def test_native_gate_name_conflict() -> None:
    """A CX calibration named cs would be read back as controlled S."""
    target = Target(num_qubits=2)
    target.add_instruction(CXGate(), name="cs")
    circuit = QuantumCircuit(2)
    circuit.cx(0, 1)
    conflict = CompilerTarget.from_qiskit(target)
    with pytest.raises(ValueError, match="cannot be emitted as native OpenQASM"):
        serialize_native(conflict, circuit)
    with pytest.raises(ValueError, match="target does not support emitted QIR operation"):
        serialize_native(conflict, circuit, ProgramFormat.QIR_BASE_STRING)

    target.add_instruction(CXGate())
    assert_native_round_trip(CompilerTarget.from_qiskit(target), circuit)


def test_braket_aliases_global_duration_and_native_validation(monkeypatch: pytest.MonkeyPatch) -> None:
    """Native Braket spellings share compiler meaning and global calibration."""
    capability = CompilerTarget.OperationCapability
    target = CompilerTarget(
        2,
        connectivity=CompilerTarget.Connectivity.all_to_all(),
        native_operations=CompilerTarget.NativeOperations([
            capability("cnot", 2, 0),
            capability("v", 1, 0, duration=12),
            capability("phaseshift", 1, 1),
            capability("measure", 1, 0),
        ]),
        duration_unit=CompilerTarget.DurationUnit("ns", 1.0),
    )
    backend = backend_for_snapshot(monkeypatch, target)
    assert {"cx", "sx", "p"} <= backend.target.operation_names
    for qubit in range(2):
        assert backend.target.durations().get("sx", [qubit], unit="s") == pytest.approx(12e-9)
    circuit = QuantumCircuit(2)
    circuit.sx(0)
    circuit.p(0.3, 0)
    circuit.cx(0, 1)
    assert_native_round_trip(target, circuit)


def test_ddsim_target_controlled_gates() -> None:
    """DDSIM exposes one CP spelling and retains native controls through Qiskit."""
    backend = QDMIBackend(open_ddsim_device(4))
    assert "cp" in backend.target.operation_names
    assert "cu1" not in backend.target.operation_names
    circuit = QuantumCircuit(4)
    circuit.mcp(0.3, [0, 1, 2], 3)
    assert transpile(circuit, backend, optimization_level=0).count_ops() == {"mcphase": 1}

    circuit.mcx([0, 1, 2], 3)
    circuit.append(C3SXGate(), range(4))
    for width in (None, 4):
        environment = TargetEnvironment.from_qiskit(backend.target, native_num_qubits=width, strict=True)
        compiled = compile_program(circuit, target=environment)
        assert compiled.count_ops() == circuit.count_ops()
        np.testing.assert_allclose(Operator.from_circuit(compiled).data, Operator(circuit).data, atol=1e-12)
        if width is None:
            assert {"mcx", "mcphase", "c3sx"} <= environment.target.to_qiskit().operation_names
            assert_native_round_trip(environment.target, circuit)

    circuit.id(0)
    circuit.cs(1, 2)
    circuit.csdg(2, 3)
    assert_native_round_trip(backend.target_environment.target, circuit)


def test_mcphase_requires_unrestricted_cp() -> None:
    """A two-qubit MCPhase exports as CP, which must be available at any angle."""
    target = Target(num_qubits=2)
    target.add_instruction(CXGate())
    target.add_instruction(MCPhaseGate, name="mcphase")
    with pytest.raises(ValueError, match="mcphase"):
        TargetEnvironment.from_qiskit(target, strict=True)


def test_ddsim_native_cu3_preserves_control_phase() -> None:
    """Interference on the control detects a phase error in native CU3."""
    backend = QDMIBackend(open_ddsim_device(2))
    circuit = QuantumCircuit(2, 1)
    circuit.h(0)
    circuit.append(CU3Gate(0, np.pi, np.pi), [0, 1])
    circuit.h(0)
    circuit.measure(0, 0)
    assert backend.run(circuit, shots=16).result().get_counts() == {"0": 16}


@pytest.mark.parametrize(
    ("name", "parameters", "gate"),
    [
        ("p", 1, AnnotatedOperation(U1Gate(0.25), ControlModifier(1))),
        ("cx", 0, CXGate(ctrl_state=0)),
    ],
    ids=["plain-alias", "open-control"],
)
def test_native_control_matching_preserves_control_semantics(
    name: str, parameters: int, gate: Gate | AnnotatedOperation
) -> None:
    """A two-site plain alias and an opposite control state are both different operations."""
    target = CompilerTarget(
        2,
        connectivity=CompilerTarget.Connectivity.all_to_all(),
        native_operations=CompilerTarget.NativeOperations([CompilerTarget.OperationCapability(name, 2, parameters)]),
    )
    circuit = QuantumCircuit(2)
    circuit.append(gate, [0, 1])
    environment = TargetEnvironment(target, PayloadSpecification.from_program_format(ProgramFormat.QPY))
    with pytest.raises(
        ValueError, match=r"cannot be emitted as native Qiskit cp on qubits \(0, 1\)|not native for the target"
    ):
        serialize_program(circuit, target=environment)


def test_sparse_global_gates_do_not_enumerate_placements(monkeypatch: pytest.MonkeyPatch) -> None:
    """A missing computational site does not expand global three-qubit support."""
    capability = CompilerTarget.OperationCapability
    target = CompilerTarget(
        127,
        connectivity=CompilerTarget.Connectivity.all_to_all(),
        native_operations=CompilerTarget.NativeOperations([
            capability("x", 1, 0),
            capability("measure", 1, 0, [[site] for site in range(126)]),
            capability("ccx", 3, 0),
        ]),
    )
    backend = backend_for_snapshot(monkeypatch, target)
    assert set(backend.target["ccx"]) == {None}


def test_native_pulse_requires_its_declared_native_name() -> None:
    """A one-parameter native pulse cannot be renamed to a two-parameter PRX."""
    capability = CompilerTarget.OperationCapability
    target = CompilerTarget(
        1,
        connectivity=CompilerTarget.Connectivity.all_to_all(),
        native_operations=CompilerTarget.NativeOperations([
            capability("prx", 1, 2),
            capability("measure", 1, 0),
        ]),
    )
    circuit = QuantumCircuit(1)
    circuit.append(Gate("gpi", 1, [0.25]), [0])
    with pytest.raises(ValueError, match="not native for the target"):
        serialize_native(target, circuit)


@pytest.mark.parametrize("name", ["gpi", "gpi2"])
@pytest.mark.parametrize("phase", [None, 0.25])
def test_native_r_alias_round_trip(monkeypatch: pytest.MonkeyPatch, name: str, phase: float | None) -> None:
    """Backend pulse definitions are recognized by strict native target import."""
    capability = CompilerTarget.OperationCapability
    target = CompilerTarget(
        1,
        connectivity=CompilerTarget.Connectivity.all_to_all(),
        native_operations=CompilerTarget.NativeOperations([
            capability(name, 1, 1, fixed_parameters=[phase]),
            capability(name, 1, 1, fixed_parameters=[0.75]),
            capability("sx", 1, 0),
            capability("rz", 1, 1),
            capability("gphase", 0, 1),
            capability("measure", 1, 0),
        ]),
    )
    backend = backend_for_snapshot(monkeypatch, target)
    restored = TargetEnvironment.from_qiskit(backend.target, strict=True)
    for original, actual in zip(
        sorted(target.operations, key=lambda op: op.name),
        sorted(restored.target.operations, key=lambda op: op.name),
        strict=True,
    ):
        assert actual.name == original.name
        assert actual.canonical_name == original.canonical_name
        assert actual.fixed_parameters == original.fixed_parameters
    circuit = QuantumCircuit(1)
    if phase is None:
        circuit.append(backend.target.operation_from_name(name), [0])
        circuit.assign_parameters([0.25], inplace=True)
    else:
        source = QuantumCircuit(1)
        source.r(np.pi if name == "gpi" else np.pi / 2, 0.75, 0)
        circuit = compile_program(source, target=restored, include_output_layout=False)
        assert circuit.count_ops() == {name: 1}
        np.testing.assert_allclose(Operator(circuit).data, Operator(source).data, atol=1e-12, rtol=0)
    program = serialize_program(
        circuit,
        target=TargetEnvironment(target, PayloadSpecification.from_program_format(ProgramFormat.QPY)),
    )
    assert isinstance(program.payload, bytes)
    (decoded,) = qpy.load(BytesIO(program.payload))
    assert decoded.count_ops() == {name: 1}
    np.testing.assert_allclose(Operator(decoded).data, Operator(circuit).data, atol=1e-12)
