# Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
# Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
# All rights reserved.
#
# SPDX-License-Identifier: MIT
#
# Licensed under the MIT License

"""Behavioral tests for Qiskit circuit import and export."""

from __future__ import annotations

import importlib
import re
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from typing import TYPE_CHECKING
from uuid import UUID

import numpy as np
import pytest
import qiskit
from qiskit import ClassicalRegister, QuantumCircuit, QuantumRegister, qpy, transpile
from qiskit.circuit import (
    AnnotatedOperation,
    Barrier,
    Clbit,
    ControlModifier,
    Duration,
    Gate,
    Instruction,
    InverseModifier,
    Measure,
    Parameter,
    ParameterExpression,
    ParameterVector,
    PowerModifier,
    Qubit,
    Store,
    library,
)
from qiskit.circuit.classical import expr, types
from qiskit.circuit.controlflow import CASE_DEFAULT, IfElseOp
from qiskit.circuit.parametervector import ParameterVectorElement
from qiskit.converters import circuit_to_dag
from qiskit.quantum_info import Operator, Statevector
from qiskit.transpiler import Layout, Target, TranspileLayout
from qiskit_support import supports_qiskit_translation
from typing_extensions import override

from mqt.core.mlir import (
    CompilationOptions,
    CompiledProgram,
    CompilerTarget,
    MappingOptions,
    OutputFormat,
    PayloadEncoding,
    PayloadFormat,
    PayloadSpecification,
    ProgramCapability,
    QCProgram,
    TargetEnvironment,
    VerificationVerdict,
    compile_program,
    decode_counts,
    decode_shots,
    sample,
    serialize_program,
    simulate,
    submit_program,
    verify,
)
from mqt.core.qdmi import ProgramFormat, open_ddsim_device

if TYPE_CHECKING:
    from collections.abc import Callable

    from numpy.typing import NDArray
    from qiskit.circuit.annotated_operation import Modifier

if not supports_qiskit_translation():
    pytest.skip(f"No registered Qiskit adapter for {qiskit.__version__}", allow_module_level=True)


def _random_unitary(dimension: int, seed: int) -> NDArray[np.complex128]:
    """Return a seeded dense unitary. Qiskit's generator imports SciPy's statistics module."""
    rng = np.random.default_rng(seed)
    return np.linalg.qr(rng.normal(size=(dimension, dimension)) + 1j * rng.normal(size=(dimension, dimension)))[0]


def _test_payload_specification() -> PayloadSpecification:
    """Return the selected payload contract for target tests."""
    return PayloadSpecification(PayloadFormat("qir", "2.1.0", "base", PayloadEncoding.BINARY))


def _test_target_environment(target: CompilerTarget) -> TargetEnvironment:
    """Pair a compiler target with the test payload specification.

    Returns:
        The complete target environment.
    """
    return TargetEnvironment(target, _test_payload_specification())


STANDARD_GATES = (
    library.GlobalPhaseGate(0.37),
    library.IGate(),
    library.XGate(),
    library.YGate(),
    library.ZGate(),
    library.HGate(),
    library.SGate(),
    library.SdgGate(),
    library.TGate(),
    library.TdgGate(),
    library.SXGate(),
    library.SXdgGate(),
    library.PhaseGate(0.1),
    library.RXGate(0.2),
    library.RYGate(0.3),
    library.RZGate(0.4),
    library.RGate(0.5, 0.6),
    library.UGate(0.1, 0.2, 0.3),
    library.U1Gate(0.2),
    library.U2Gate(0.2, 0.3),
    library.U3Gate(0.2, 0.3, 0.4),
    library.CXGate(),
    library.CXGate(ctrl_state=0),
    library.CYGate(),
    library.CZGate(),
    library.CHGate(),
    library.CPhaseGate(0.4),
    library.CRXGate(0.4),
    library.CRYGate(0.4),
    library.CRYGate(0.4, ctrl_state=0),
    library.CRZGate(0.4),
    library.CUGate(0.1, 0.2, 0.3, 0.4),
    library.CUGate(0.1, 0.2, 0.3, 0.4, ctrl_state=0),
    library.CU1Gate(0.2),
    library.CU3Gate(0.1, 0.2, 0.3),
    library.SwapGate(),
    library.CSwapGate(),
    library.iSwapGate(),
    library.DCXGate(),
    library.ECRGate(),
    library.RXXGate(0.5),
    library.RYYGate(0.5),
    library.RZXGate(0.5),
    library.RZZGate(0.5),
    library.XXPlusYYGate(0.6, 0.7),
    library.XXMinusYYGate(0.6, 0.7),
    library.CCXGate(),
    library.CCZGate(),
    library.RCCXGate(),
    library.C3XGate(),
    library.C3SXGate(),
    library.RC3XGate(),
)


def test_native_api_initialization_supports_concurrent_translation() -> None:
    """Initialize and reuse the native Qiskit API from concurrent translations."""

    def _round_trip(index: int) -> None:
        circuit = QuantumCircuit(1)
        circuit.x(0)
        circuit.rz(index / 8, 0)
        retained = QCProgram.from_qiskit(circuit)
        for offset in range(40):
            other = QuantumCircuit(1)
            other.rx((index + offset) / 16, 0)
            assert QCProgram.from_qiskit(other).to_qiskit() == other
        assert retained.to_qiskit() == circuit

    with ThreadPoolExecutor(max_workers=8) as executor:
        list(executor.map(_round_trip, range(8)))


@pytest.mark.parametrize(
    "gate",
    [
        *STANDARD_GATES,
        pytest.param(library.GlobalPhaseGate(0.37).control(2, annotated=True), id="controlled_phase"),
        pytest.param(AnnotatedOperation(library.GlobalPhaseGate(0.37), InverseModifier()), id="inverse_phase"),
        library.PhaseGate(0.25).control(2, annotated=False),
        library.RXGate(0.2).control(2, annotated=False),
        library.SwapGate().control(2, annotated=False),
    ],
    ids=lambda gate: gate.name,
)
def test_standard_gates_round_trip(gate: Gate) -> None:
    """Translate each supported gate family in both directions."""
    circuit = QuantumCircuit(gate.num_qubits)
    circuit.append(gate, range(gate.num_qubits))

    restored = QCProgram.from_qiskit(circuit).to_qiskit()

    assert np.allclose(Operator(restored).data, Operator(circuit).data)


@pytest.mark.parametrize(
    ("operation", "name"),
    [
        pytest.param(AnnotatedOperation(library.RXGate(0.3), PowerModifier(2)), "rx", id="pow_rx"),
        pytest.param(
            AnnotatedOperation(library.XXPlusYYGate(0.4, 0.2), InverseModifier()), "xx_plus_yy", id="inv_xx_plus_yy"
        ),
    ],
)
def test_modifiers_fold_into_named_gates_on_export(operation: AnnotatedOperation, name: str) -> None:
    """Fold powers and inverses of standard gates instead of exporting dense unitaries."""
    circuit = QuantumCircuit(operation.num_qubits)
    circuit.append(operation, range(operation.num_qubits))

    restored = QCProgram.from_qiskit(circuit).to_qiskit()

    assert dict(restored.count_ops()) == {name: 1}
    np.testing.assert_allclose(Operator(restored).data, Operator(circuit).data, atol=1e-12)


def test_export_powered_call_after_boundary_cancellation() -> None:
    """Keep the powered call exportable when another call cancels an input gate."""
    source = """
        OPENQASM 3; include "stdgates.inc";
        gate pair a { s a; h a; }
        qubit[2] q;
        h q;
        sdg q[0]; pair q[0];
        pow(2) @ pair q[1];
    """
    circuit = compile_program(source, output=OutputFormat.QISKIT, qco_pipeline="quantum-ipo")
    (restored,) = qpy.load(BytesIO(compile_program(source, output=OutputFormat.QPY, qco_pipeline="quantum-ipo")))
    for result in (circuit, restored):
        actual = Statevector.from_instruction(result)
        np.testing.assert_allclose(actual.data, [np.exp(1j * np.pi / 4), 0, 0, 0], atol=1e-12, rtol=0)


def test_export_nested_power_bodies() -> None:
    """Keep the inner exponent constant and the rotation angle bindable."""
    program = QCProgram.from_mlir_str("""module {
      func.func @main(%x: f64 {mqt.input_name = "x"}) attributes {mqt.entry_point} {
        %two = arith.constant 2.0 : f64
        %q = qc.alloc : !qc.qubit
        qc.pow(%two) (%a = %q) {
          qc.s %a : !qc.qubit
          qc.pow(%two) (%b = %a) {
            qc.h %b : !qc.qubit
            qc.rx(%x) %b : !qc.qubit
            qc.yield
          } : !qc.qubit
          qc.yield
        } : !qc.qubit
        qc.dealloc %q : !qc.qubit
        return
      }
    }""")
    actual = program.to_qiskit().assign_parameters({"x": 0.34})
    expected = QuantumCircuit(1)
    for _ in range(2):
        expected.s(0)
        for _ in range(2):
            expected.h(0)
            expected.rx(0.34, 0)
    np.testing.assert_allclose(Operator(actual).data, Operator(expected).data, atol=1e-12, rtol=0)


def test_export_negative_power_of_controlled_u() -> None:
    """Keep the phase inside the control when splitting the powered body."""
    source = 'OPENQASM 3; include "stdgates.inc"; qubit a; qubit b; pow(-2) @ cu(0.7, 0.2, -0.5, -0.3) a, b;'
    gate = library.CUGate(0.7, 0.2, -0.5, -0.3)
    expected = np.linalg.matrix_power(Operator(gate).data, -2)
    direct = QCProgram.from_openqasm_str(source).to_qiskit()
    compiled = compile_program(source, output=OutputFormat.QISKIT)
    for circuit in (direct, compiled):
        np.testing.assert_allclose(Operator(circuit).data, expected, atol=1e-12, rtol=0)


@pytest.mark.parametrize("outer", [2, -2])
def test_export_power_of_controlled_power_preserves_phase(outer: int) -> None:
    """Move the control outside both powers before splitting the phase from U."""
    source = (
        f'OPENQASM 3; include "stdgates.inc"; qubit[2] q; pow({outer}) @ ctrl @ pow(2) @ U(0.7, 0.2, -0.5) q[0], q[1];'
    )
    # OpenQASM 3 U adds a phase of θ/2 relative to Qiskit's U.
    gate = library.CUGate(0.7, 0.2, -0.5, 0.7 / 2)
    expected = np.linalg.matrix_power(Operator(gate).data, 2 * outer)
    actual = QCProgram.from_openqasm_str(source).to_qiskit()
    np.testing.assert_allclose(Operator(actual).data, expected, atol=1e-12, rtol=0)


def test_export_power_cancels_nested_control() -> None:
    """Remove controls whose bodies become empty after power folding."""
    source = 'OPENQASM 3; include "stdgates.inc"; qubit[3] q; pow(2) @ ctrl @ cx q[2], q[1], q[0];'
    circuit = QCProgram.from_openqasm_str(source).to_qiskit()
    np.testing.assert_allclose(Operator(circuit).data, np.eye(8), atol=1e-12, rtol=0)


def test_export_power_cancels_deeply_nested_controls() -> None:
    """Remove a controlled identity even beyond the default greedy iteration limit."""
    controls = 12
    operands = ", ".join(f"q[{i}]" for i in range(controls + 1))
    header = f'OPENQASM 3; include "stdgates.inc"; qubit[{controls + 1}] q; '
    source = header + "pow(2) @ " + "ctrl @ " * controls + f"x {operands};"
    circuit = QCProgram.from_openqasm_str(source).to_qiskit()
    assert circuit.num_qubits == controls + 1
    assert not circuit.data


def test_controlled_cu_keeps_its_relative_phase() -> None:
    """An extra control wraps the whole CU, including its phase."""
    circuit = QuantumCircuit(3)
    circuit.append(AnnotatedOperation(library.CUGate(0.1, 0.2, 0.3, 0.4), ControlModifier(1)), [2, 0, 1])

    restored = QCProgram.from_qiskit(circuit).to_qiskit()
    np.testing.assert_allclose(Operator(restored).data, Operator(circuit).data, atol=1e-12)
    with pytest.raises(RuntimeError, match="Native import requires concrete gates"):
        QCProgram.from_qiskit(circuit, native=True)


def test_symbolic_standard_gates_round_trip() -> None:
    """Preserve each parameterized gate's identity when exporting symbols."""
    circuit = QuantumCircuit(4)
    for index, gate in enumerate(STANDARD_GATES):
        if gate.params:
            symbolic = gate.to_mutable()
            symbolic.params = [Parameter(f"p{index}_{position}") for position in range(len(gate.params))]
            circuit.append(symbolic, range(gate.num_qubits))

    restored = QCProgram.from_qiskit(circuit).to_qiskit()
    assert restored.parameters == circuit.parameters
    values = {parameter: (index + 1) / 100 for index, parameter in enumerate(circuit.parameters)}
    np.testing.assert_allclose(
        Operator(restored.assign_parameters(values)).data,
        Operator(circuit.assign_parameters(values)).data,
        atol=1e-12,
    )


def test_dense_unitary_round_trip_preserves_qarg_mapping_and_source_data() -> None:
    """Preserve a dense unitary and its qubit mapping without changing source data."""
    local = QuantumCircuit(2)
    local.global_phase = 0.23
    local.h(0)
    local.cx(0, 1)
    local.rz(0.37, 1)

    circuit = QuantumCircuit(3)
    circuit.x(1)
    local_operator = Operator(local)
    circuit.append(library.UnitaryGate(local_operator), [2, 0])
    source_data = list(circuit.data)
    source_operator = Operator(circuit)

    program = QCProgram.from_qiskit(circuit)
    assert "qc.unitary" in program.ir
    restored = program.to_qiskit()

    assert np.allclose(Operator(restored).data, source_operator.data)
    assert np.allclose(Operator(circuit).data, source_operator.data)
    assert list(circuit.data) == source_data
    assert circuit.count_ops() == {"x": 1, "unitary": 1}
    assert restored.count_ops() == {"x": 1, "unitary": 1}
    restored_unitary = next(item for item in restored.data if item.operation.name == "unitary")
    assert [restored.find_bit(qubit).index for qubit in restored_unitary.qubits] == [2, 0]
    assert np.allclose(Operator(restored_unitary.operation).data, local_operator.data)


@pytest.mark.parametrize("num_qubits", [1, 2, 3])
def test_dense_unitary_round_trip(num_qubits: int) -> None:
    """Preserve one-, two-, and three-qubit dense unitaries."""
    circuit = QuantumCircuit(num_qubits)
    matrix = _random_unitary(2**num_qubits, seed=100 + num_qubits)
    circuit.append(library.UnitaryGate(matrix), range(num_qubits))

    program = QCProgram.from_qiskit(circuit)
    assert "qc.unitary" in program.ir
    restored = program.to_qiskit()

    assert np.allclose(Operator(restored).data, Operator(circuit).data)
    assert restored.count_ops() == {"unitary": 1}


def test_dense_unitary_import_rejects_more_than_eight_qubits() -> None:
    """Reject oversized matrices before constructing a compiler program."""
    circuit = QuantumCircuit(9)
    circuit.append(
        library.UnitaryGate(np.eye(2**9), check_input=False),
        range(9),
    )

    with pytest.raises(RuntimeError, match=r"supports at most \d+ qubits"):
        QCProgram.from_qiskit(circuit)


def test_quantum_volume_unitaries_remain_dense() -> None:
    """Preserve the dense two-qubit unitaries used by Quantum Volume."""
    circuit = library.quantum_volume(4, depth=3, seed=12345)
    assert circuit.count_ops().get("unitary") == 6

    program = QCProgram.from_qiskit(circuit)
    assert program.ir.count("qc.unitary") == 6
    restored = program.to_qiskit()

    assert np.allclose(Operator(restored).data, Operator(circuit).data)
    assert restored.count_ops().get("unitary") == 6


def test_two_qubit_dense_unitary_compiles_to_target_basis() -> None:
    """Synthesize a dense unitary while preserving its qubit order and phase."""
    circuit = QuantumCircuit(2)
    circuit.append(library.UnitaryGate(_random_unitary(4, seed=2136)), [0, 1])
    target = CompilerTarget(
        2,
        connectivity=CompilerTarget.Connectivity.all_to_all(),
        native_operations=CompilerTarget.NativeOperations([
            CompilerTarget.OperationCapability("measure", 1, 0),
            CompilerTarget.OperationCapability("u", 1, 3),
            CompilerTarget.OperationCapability("cx", 2, 0),
            CompilerTarget.OperationCapability("gphase", 0, 1),
        ]),
    )
    program = QCProgram.from_qiskit(circuit).to_qco()

    program.compile_for_target(_test_target_environment(target))
    assert "qco.unitary" not in program.ir
    restored = program.to_qiskit(target=target)

    assert restored.size() > 0
    assert set(restored.count_ops()) <= {"u", "cx"}
    np.testing.assert_allclose(Operator.from_circuit(restored).data, Operator(circuit).data, atol=1e-12, rtol=0)


@pytest.mark.parametrize("decompose", [False, True])
@pytest.mark.parametrize("gate", [library.PhaseGate, library.RYGate])
def test_symbolic_multi_controlled_rotations_bind(
    gate: type[library.PhaseGate | library.RYGate], *, decompose: bool
) -> None:
    """Export and bind controlled rotations, with and without decomposition."""
    theta = Parameter("theta")
    circuit = QuantumCircuit(3)
    circuit.append(AnnotatedOperation(gate(theta), ControlModifier(2)), circuit.qubits)
    program = QCProgram.from_qiskit(circuit).to_qco()

    if decompose:
        program.decompose_multi_controlled()
    restored = program.to_qiskit()

    assert {parameter.name for parameter in restored.parameters} == {theta.name}
    if decompose:
        assert all(item.operation.num_qubits <= 2 for item in restored.data)
    expected = circuit.assign_parameters({theta: -0.61})
    actual = restored.assign_parameters({theta: -0.61})
    assert np.allclose(Operator(actual).data, Operator(expected).data, atol=1e-10, rtol=0)


def test_controlled_dense_unitary_export_preserves_operation_order() -> None:
    """Export a controlled dense matrix with a Qiskit control annotation."""
    program = QCProgram.from_mlir_str(
        """module {
  func.func @main() attributes {mqt.entry_point} {
    %control = qc.alloc : !qc.qubit
    %target = qc.alloc : !qc.qubit
    qc.x %control : !qc.qubit
    qc.ctrl(%control) targets (%argument = %target) {
      qc.unitary dense<[[(0.0,0.0), (1.0,0.0)],
                        [(1.0,0.0), (0.0,0.0)]]>
          : tensor<2x2xcomplex<f64>> %argument : !qc.qubit
      qc.yield
    } : {!qc.qubit}, {!qc.qubit}
    qc.z %target : !qc.qubit
    qc.dealloc %control : !qc.qubit
    qc.dealloc %target : !qc.qubit
    return
  }
}
"""
    )

    restored = program.to_qiskit()

    assert [item.operation.name for item in restored.data[:1]] == ["x"]
    assert [item.operation.name for item in restored.data[2:]] == ["z"]
    controlled = restored.data[1]
    assert isinstance(controlled.operation, AnnotatedOperation)
    assert len(controlled.operation.modifiers) == 1
    modifier = controlled.operation.modifiers[0]
    assert isinstance(modifier, ControlModifier)
    assert modifier.num_ctrl_qubits == 1
    assert modifier.ctrl_state == 1
    assert [restored.find_bit(qubit).index for qubit in controlled.qubits] == [0, 1]
    expected = QuantumCircuit(2)
    expected.x(0)
    expected.cx(0, 1)
    expected.z(1)
    assert np.allclose(Operator(restored).data, Operator(expected).data)


def test_wrapped_dense_unitary_import_avoids_unsafe_c_accessor() -> None:
    """Import wrapped dense matrices without entering Qiskit's C accessor."""
    script = """
import numpy as np
from qiskit import QuantumCircuit
from qiskit.circuit import (
    AnnotatedOperation,
    ControlModifier,
    InverseModifier,
    Measure,
    PowerModifier,
)
from qiskit.circuit.library import UnitaryGate
from mqt.core.mlir import QCProgram

unitary = UnitaryGate(np.array([[0.0, 1.0], [1.0, 0.0]]))
renamed = UnitaryGate(np.array([[0.0, 1.0], [1.0, 0.0]]))
renamed.name = "renamed_unitary"
operations = [
    unitary.control(1),
    AnnotatedOperation(unitary, []),
    AnnotatedOperation(unitary, InverseModifier()),
    AnnotatedOperation(unitary, PowerModifier(0.5)),
    AnnotatedOperation(unitary, ControlModifier(1)),
    renamed,
]
for operation in operations:
    circuit = QuantumCircuit(operation.num_qubits)
    circuit.append(operation, circuit.qubits)
    program = QCProgram.from_qiskit(circuit)
    assert "qc.unitary" in program.ir
"""

    subprocess.run([sys.executable, "-c", script], check=True)  # ruff: ignore[subprocess-without-shell-equals-true]


@pytest.mark.parametrize(
    ("base", "modifier", "expected", "round_trip"),
    [
        ("unitary", InverseModifier(), "qc.inv", True),
        ("unitary", PowerModifier(0.5), "qc.pow", False),
        ("unitary", ControlModifier(2), "qc.ctrl", True),
        ("rotation", InverseModifier(), "qc.inv", True),
        ("rotation", PowerModifier(0.5), "qc.pow", False),
        ("rotation", PowerModifier(-1.0), "qc.pow", True),
        ("rotation", ControlModifier(1), "qc.ctrl", True),
        ("rotation", ControlModifier(2), "qc.ctrl", False),
    ],
)
def test_numeric_modifiers_round_trip(base: str, modifier: Modifier, expected: str, *, round_trip: bool) -> None:
    """Import numeric modifiers and export their constructible Qiskit equivalents."""
    gate = library.UnitaryGate(np.diag([1.0, 1.0j])) if base == "unitary" else library.RYGate(0.25)
    operation = AnnotatedOperation(gate, modifier)
    circuit = QuantumCircuit(operation.num_qubits)
    circuit.append(operation, circuit.qubits)

    program = QCProgram.from_qiskit(circuit)

    assert expected in program.ir
    if base == "unitary":
        assert "qc.unitary" in program.ir
    if round_trip:
        restored = program.to_qiskit()
        assert np.allclose(Operator(restored).data, Operator(circuit).data)


def test_controlled_dense_unitary_round_trip_preserves_qarg_order() -> None:
    """Preserve controls and target ordering around an asymmetric matrix."""
    operation = library.UnitaryGate(_random_unitary(4, seed=2136)).control(1)
    circuit = QuantumCircuit(4)
    circuit.append(operation, [3, 0, 2])

    program = QCProgram.from_qiskit(circuit)
    assert "qc.ctrl" in program.ir
    assert "qc.unitary" in program.ir
    restored = program.to_qiskit()

    controlled = restored.data[0]
    assert [restored.find_bit(qubit).index for qubit in controlled.qubits] == [3, 0, 2]
    assert np.allclose(Operator(restored).data, Operator(circuit).data)


def test_inverse_controlled_dense_unitary_round_trip() -> None:
    """Preserve inverse and control modifiers around one dense unitary."""
    unitary = library.UnitaryGate(np.asarray([[1.0, 0.0], [0.0, 1.0j]]))
    operation = AnnotatedOperation(
        AnnotatedOperation(unitary, ControlModifier(1)),
        InverseModifier(),
    )
    circuit = QuantumCircuit(2)
    circuit.append(operation, circuit.qubits)

    program = QCProgram.from_qiskit(circuit)
    assert "qc.ctrl" in program.ir
    assert "qc.inv" in program.ir
    restored = program.to_qiskit()

    assert np.allclose(Operator(restored).data, Operator(circuit).data)


def test_inverse_controlled_u_preserves_relative_phase() -> None:
    """Invert the controlled phase along with the three U angles."""
    program = QCProgram.from_mlir_str(
        """module {
  func.func @main(%a: f64 {mqt.input_name = "a"}) attributes {mqt.entry_point} {
    %c = qc.alloc : !qc.qubit
    %q = qc.alloc : !qc.qubit
    %phi = arith.constant 0.2 : f64
    %lambda = arith.constant 0.3 : f64
    %gamma = arith.constant 0.4 : f64
    qc.inv (%control = %c, %t = %q) {
      qc.ctrl(%control) targets (%v = %t) {
        qc.gphase(%gamma)
        qc.u(%a, %phi, %lambda) %v : !qc.qubit
        qc.yield
      } : {!qc.qubit}, {!qc.qubit}
      qc.yield
    } : !qc.qubit, !qc.qubit
    qc.dealloc %c : !qc.qubit
    qc.dealloc %q : !qc.qubit
    return
  }
}"""
    )
    restored = program.to_qiskit().assign_parameters([0.81])
    expected = library.CUGate(0.81, 0.2, 0.3, 0.4).inverse()
    np.testing.assert_allclose(Operator(restored).data, Operator(expected).data, atol=1e-12, rtol=0)


def test_excessively_nested_annotated_operation_is_rejected() -> None:
    """Bound annotated-operation traversal before recursive normalization."""
    operation: Gate | AnnotatedOperation = library.XGate()
    for _ in range(64):
        operation = AnnotatedOperation(operation, InverseModifier())
    for gate in (operation, AnnotatedOperation(library.XGate(), [InverseModifier()] * 64)):
        circuit = QuantumCircuit(1)
        circuit.append(gate, [0])
        with pytest.raises(RuntimeError, match="annotated operations exceed the nesting limit of 64"):
            QCProgram.from_qiskit(circuit)


@pytest.mark.parametrize("controls", [1, 2, 3, 4, 5])
def test_variable_arity_mcx_is_imported(controls: int) -> None:
    """Normalize each MCX arity to X with its actual control count."""
    gate = library.MCXGate(controls)
    circuit = QuantumCircuit(gate.num_qubits)
    circuit.append(gate, circuit.qubits)

    program = QCProgram.from_qiskit(circuit)
    control = next(line for line in program.ir.splitlines() if "qc.ctrl(" in line)

    assert control.split(") targets", maxsplit=1)[0].count("%") == controls
    assert "qc.x" in program.ir


@pytest.mark.parametrize(
    ("base", "controls", "targets", "ctrl_state", "wrapped"),
    [
        (library.XGate(), 1, 1, None, False),
        (library.XGate(), 1, 1, 0, False),
        (library.XGate(), 2, 3, None, False),
        (library.RYGate(0.37), 2, 3, 0, True),
        (library.RYGate(0.37), 2, 3, 1, True),
        (library.RYGate(0.37), 2, 3, 2, False),
    ],
)
def test_multi_target_controlled_gate_round_trip(
    base: Gate, controls: int, targets: int, ctrl_state: int | None, *, wrapped: bool
) -> None:
    """MCMT matrices include every target, control polarity, and outer modifier."""
    gate = library.MCMTGate(base, controls, targets, ctrl_state=ctrl_state)
    if wrapped:
        gate = AnnotatedOperation(gate, [InverseModifier(), ControlModifier(1)])
    circuit = QuantumCircuit(gate.num_qubits)
    circuit.append(gate, list(reversed(range(gate.num_qubits))))

    restored = QCProgram.from_qiskit(circuit).to_qiskit()

    assert np.allclose(Operator(restored).data, Operator(circuit).data)


def test_flat_circuit_round_trip_preserves_supported_metadata() -> None:
    """Preserve operations, phase, and canonical register names."""
    qreg = QuantumRegister(2, "input")
    creg = ClassicalRegister(2, "output")
    circuit = QuantumCircuit(qreg, creg, global_phase=0.125)
    circuit.h(0)
    circuit.cx(0, 1)
    circuit.reset(0)
    circuit.barrier()
    circuit.measure(range(2), range(2))

    program = QCProgram.from_qiskit(circuit)
    assert 'mqt.register_name = "input"' in program.ir
    assert 'cbit.alloc(#cbit.init<zero>) {mqt.register_name = "output"}' in program.ir
    restored = program.to_qiskit()

    assert restored.global_phase == pytest.approx(0.125)
    assert [(reg.name, len(reg)) for reg in restored.qregs] == [("input", 2)]
    assert [(reg.name, len(reg)) for reg in restored.cregs] == [("output", 2)]
    assert [item.operation.name for item in restored.data] == [
        "h",
        "cx",
        "reset",
        "barrier",
        "measure",
        "measure",
    ]


def test_openqasm2_measurements_export_with_zero_initialized_register() -> None:
    """Export an OpenQASM 2 zero-initialized result register."""
    program = QCProgram.from_openqasm_str(
        """OPENQASM 2.0;
include "qelib1.inc";
qreg q[2];
creg c[2];
x q[1];
measure q[1] -> c[0];
measure q[0] -> c[1];
"""
    )

    restored = program.to_qiskit()

    assert [(register.name, len(register)) for register in restored.qregs] == [("q", 2)]
    assert [(register.name, len(register)) for register in restored.cregs] == [("c", 2)]
    assert [item.operation.name for item in restored.data] == ["x", "measure", "measure"]
    measurements = [item for item in restored.data if item.operation.name == "measure"]
    assert [
        (restored.find_bit(item.qubits[0]).index, restored.find_bit(item.clbits[0]).index) for item in measurements
    ] == [(1, 0), (0, 1)]


def test_region_local_measurement_bits_round_trip() -> None:
    """Keep loop-local syndrome storage usable in circuit and QASM exports."""
    program = QCProgram.from_openqasm_str("""OPENQASM 3.1;
include "stdgates.inc";
qubit[2] data;
qubit flag;
x data[0];
for int round in [0:1] {
  reset flag;
  cx data, flag;
  bit syndrome = measure flag;
  if (syndrome) { x data[1]; }
}
bit[2] result = measure data;
""")
    circuit = program.to_qiskit(copy=True)
    assert circuit.count_ops()["for_loop"] == 1
    assert (
        next(op.operation.blocks[0] for op in circuit.data if op.operation.name == "for_loop").count_ops()["measure"]
        == 1
    )
    assert all(key.startswith("11") for key in sample(circuit, shots=8, seed=1))
    emitted = program.to_openqasm3().source
    assert emitted.index("for ") < emitted.index("\n  bit ")
    assert sample(emitted, shots=8, seed=1) == {"11": 8}


def test_local_bit_initialization_on_loop_reentry() -> None:
    """Reuse circuit storage without carrying local bit values into the next iteration."""
    program = _single_qubit_program(
        [
            "%classical = cbit.alloc(#cbit.init<zero>) : !cbit.reg<1>",
            "%zero = arith.constant 0 : index",
            "%one = arith.constant 1 : index",
            "%two = arith.constant 2 : index",
            "%true = arith.constant true",
            "scf.for %i = %zero to %two step %one {",
            "  %local = cbit.alloc(#cbit.init<zero>) : !cbit.reg<1>",
            "  %value = cbit.load %local[%zero] : !cbit.reg<1>",
            "  scf.if %value { qc.x %q : !qc.qubit }",
            "  cbit.store %true, %local[%zero] : !cbit.reg<1>",
            "}",
            "%result = qc.measure %q : !qc.qubit -> i1",
            "cbit.store %result, %classical[%zero] : !cbit.reg<1>",
        ],
        returns_classical=True,
    )
    circuit = program.to_qiskit(copy=True)
    assert all(key.startswith("0") for key in sample(circuit, shots=8, seed=1))
    assert sample(program.to_openqasm3(), shots=8, seed=1) == {"0": 8}


def test_while_local_bits_import_and_export() -> None:
    """Declare measurement bits while the SCF while region is still being built."""
    program = QCProgram.from_openqasm_str("""OPENQASM 3.1;
include "stdgates.inc";
qubit q;
bit done = 0;
while (!done) {
  x q;
  bit local = measure q;
  if (local) { done = 1; }
}
bit result = measure q;
""")
    circuit = program.to_qiskit(copy=True)
    assert circuit.count_ops()["while_loop"] == 1
    assert all(key.startswith("11") for key in sample(circuit, shots=8, seed=1))
    assert sample(program.to_openqasm3(), shots=8, seed=1) == {"11": 8}


@pytest.mark.parametrize("late_value", ["false", "true"])
def test_flat_export_preserves_classical_store_order(late_value: str) -> None:
    """Preserve constant CBit stores around quantum work."""
    program = QCProgram.from_mlir_str(
        f"""module {{
  func.func @main() -> !cbit.reg<2> attributes {{mqt.entry_point}} {{
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %initial = arith.constant false
    %late = arith.constant {late_value}
    %q = qc.alloc : !qc.qubit
    %c = cbit.alloc(#cbit.init<undefined>) : !cbit.reg<2>
    cbit.store %initial, %c[%c0] : !cbit.reg<2>
    qc.x %q : !qc.qubit
    cbit.store %late, %c[%c1] : !cbit.reg<2>
    qc.dealloc %q : !qc.qubit
    return %c : !cbit.reg<2>
  }}
}}
"""
    )

    restored = program.to_qiskit()

    assert [instruction.operation.name for instruction in restored.data] == ["store", "x", "store"]
    stores = (restored.data[0], restored.data[2])
    assert all(not instruction.qubits and not instruction.clbits for instruction in stores)
    assert not restored.data[0].operation.rvalue.value
    assert bool(restored.data[2].operation.rvalue.value) is (late_value == "true")


def test_target_compiled_openqasm2_measurements_export() -> None:
    """Export initialized result registers after target compilation."""
    target = CompilerTarget(
        5,
        connectivity=CompilerTarget.Connectivity.all_to_all(),
        native_operations=CompilerTarget.NativeOperations.unrestricted(),
    )
    program = QCProgram.from_openqasm_str(
        """OPENQASM 2.0;
include "qelib1.inc";
qreg q[2];
creg c[2];
x q[1];
measure q[1] -> c[0];
measure q[0] -> c[1];
"""
    )
    mapped = program.to_qco()
    mapped.compile_for_target(_test_target_environment(target))

    restored = mapped.to_qiskit(target=target)

    assert restored.num_qubits == 5
    assert [(register.name, len(register)) for register in restored.qregs] == [("q", 5)]
    assert [(register.name, len(register)) for register in restored.cregs] == [("c", 2)]
    assert restored.layout is not None
    assert len(restored.layout.final_index_layout()) == 2
    assert restored.count_ops() == {"measure": 2, "x": 1}


def test_cleanup_forwards_measurement_results_to_qiskit_condition() -> None:
    """Export a condition after cleanup forwards its measurement loads."""
    program = QCProgram.from_openqasm_str(
        """OPENQASM 2.0;
include "qelib1.inc";
qreg q[3];
creg c[2];
measure q[0] -> c[0];
measure q[1] -> c[1];
if (c == 3) x q[2];
"""
    )
    optimized = program.to_qco()
    optimized.cleanup()

    restored = optimized.to_qiskit()

    assert restored.count_ops() == {"measure": 2, "if_else": 1}
    assert restored.data[2].operation.blocks[0].count_ops() == {"x": 1}
    condition = restored.data[2].operation.condition
    assert isinstance(condition, expr.Expr)
    assert expr.structurally_equivalent(condition, expr.equal(restored.cregs[0], 3))


def test_openqasm_register_ordering_exports_to_qiskit_expression() -> None:
    """Export first-class register ordering as a Qiskit Uint expression."""
    program = QCProgram.from_openqasm_str(
        """OPENQASM 3.1;
include "stdgates.inc";
qubit[3] q;
bit[2] c;
c[0] = measure q[0];
c[1] = measure q[1];
if (c >= 1) { x q[2]; }
"""
    )

    assert "arith.cmpi uge" in program.ir
    restored = program.to_qiskit()
    condition = restored.data[2].operation.condition

    assert isinstance(condition, expr.Expr)
    assert expr.structurally_equivalent(condition, expr.greater_equal(restored.cregs[0], 1))

    reimported = QCProgram.from_qiskit(restored)
    assert "arith.cmpi uge" in reimported.ir
    reimported_circuit = reimported.to_qiskit()
    reimported_condition = reimported_circuit.data[2].operation.condition
    assert isinstance(reimported_condition, expr.Expr)
    assert expr.structurally_equivalent(reimported_condition, expr.greater_equal(reimported_circuit.cregs[0], 1))


@pytest.mark.parametrize(
    ("comparison", "swapped"),
    [
        ("equal", "equal"),
        ("not_equal", "not_equal"),
        ("less", "greater"),
        ("less_equal", "greater_equal"),
        ("greater", "less"),
        ("greater_equal", "less_equal"),
    ],
)
@pytest.mark.parametrize("reverse", [False, True])
def test_wide_qiskit_register_comparison_round_trip(comparison: str, swapped: str, *, reverse: bool) -> None:
    """Preserve every unsigned comparison in either operand order."""
    circuit = QuantumCircuit(1, 65)
    expected = 1 << 64
    operands = (expected, circuit.cregs[0]) if reverse else (circuit.cregs[0], expected)
    with circuit.if_test(getattr(expr, comparison)(*operands)):
        circuit.x(0)

    program = QCProgram.from_qiskit(circuit)
    assert program.ir.count("cbit.read") == 1
    restored = program.to_qiskit(copy=True)
    operands = (expected, restored.cregs[0]) if reverse else (restored.cregs[0], expected)
    assert any(
        expr.structurally_equivalent(restored.data[0].operation.condition, condition)
        for condition in (
            getattr(expr, comparison)(*operands),
            getattr(expr, swapped)(*reversed(operands)),
        )
    )
    assert program.to_qco().to_jeff().ir


@pytest.mark.parametrize(
    ("width", "expected"),
    [(65, 0), (65, 1 << 64), (65, 1 << 65), (2, 4), (2, False), (2, True), (65, False), (65, True)],
    ids=[
        "zero",
        "highest-bit",
        "out-of-range",
        "narrow-out-of-range",
        "narrow-false",
        "narrow-true",
        "wide-false",
        "wide-true",
    ],
)
def test_wide_qiskit_tuple_condition_round_trip(width: int, expected: int) -> None:
    """Import integer and Boolean register equalities, folding impossible values."""
    circuit = QuantumCircuit(1, width)
    with circuit.if_test((circuit.cregs[0], expected)):
        circuit.x(0)

    program = QCProgram.from_qiskit(circuit)
    if expected >= 1 << width:
        assert "arith.constant false" in program.ir
        assert "arith.cmpi" not in program.ir
    restored = program.to_qiskit()
    if expected < 1 << width:
        assert expr.structurally_equivalent(
            restored.data[0].operation.condition, expr.equal(restored.cregs[0], int(expected))
        )
    else:
        assert not restored.data


def test_nested_wide_qiskit_tuple_condition_round_trip() -> None:
    """Resolve a captured wide register in a nested tuple condition."""
    circuit = QuantumCircuit(1, 65)
    with circuit.if_test((circuit.clbits[0], 0)), circuit.if_test((circuit.cregs[0], 1 << 64)):
        circuit.x(0)

    restored = QCProgram.from_qiskit(circuit).to_qiskit()
    body = restored.data[0].operation.blocks[0]
    assert expr.structurally_equivalent(body.data[0].operation.condition, expr.equal(restored.cregs[0], 1 << 64))


def test_wide_qiskit_reordered_register_capture() -> None:
    """Pack captured bits in the order seen by the nested block."""
    circuit = QuantumCircuit(1, 65)
    body = QuantumCircuit(1, 65)
    with body.if_test(expr.equal(body.cregs[0], 1)):
        body.x(0)
    circuit.x(0)
    circuit.measure(0, 64)
    circuit.reset(0)
    circuit.append(IfElseOp((circuit.clbits[0], 0), body), circuit.qubits, list(reversed(circuit.clbits)))
    circuit.measure(0, 0)
    expected = {f"1{'0' * 63}1": 1}
    program = QCProgram.from_qiskit(circuit)
    assert sample(program, shots=1, seed=1) == expected
    assert sample(program.to_qiskit(), shots=1, seed=1) == expected


def test_wide_qiskit_register_view_in_compound_condition() -> None:
    """Keep the packed view within the expression depth limit on export."""
    circuit = QuantumCircuit(1, 64)
    view = ClassicalRegister(bits=list(reversed(circuit.clbits)), name="view")
    index = ClassicalRegister(1, "idx")
    circuit.add_register(view)
    circuit.add_register(index)
    circuit.x(0)
    circuit.measure(0, 63)
    circuit.reset(0)
    with circuit.if_test(expr.logic_or(expr.index(view, index), expr.less(view, 1))):
        circuit.x(0)
    circuit.measure(0, 0)
    restored = QCProgram.from_qiskit(circuit).to_qiskit()
    assert sample(restored, shots=1, seed=1) == {f"01{'0' * 62}1": 1}


def test_wide_cbit_register_comparison_ignores_decimal_digit_limit() -> None:
    """Exchange wide integers without Python's decimal string conversion."""
    previous_limit = sys.get_int_max_str_digits()
    limit = sys.int_info.str_digits_check_threshold
    width = limit * 4
    expected = 1 << (width - 1)
    sys.set_int_max_str_digits(limit)
    try:
        circuit = QuantumCircuit(1, width)
        with circuit.if_test(expr.equal(circuit.cregs[0], expected)):
            circuit.x(0)

        program = QCProgram.from_qiskit(circuit)
        assert "arith.cmpi eq" in program.ir
        restored = program.to_qiskit()

        assert expr.structurally_equivalent(
            restored.data[0].operation.condition,
            expr.equal(restored.cregs[0], expected),
        )
    finally:
        sys.set_int_max_str_digits(previous_limit)


@pytest.mark.parametrize("enabled", [False, True])
def test_wide_qiskit_expression_snapshot(*, enabled: bool) -> None:
    """Keep a computed wide value across overwrites and a branch."""
    width = 150
    bits = ClassicalRegister(width, "bits")
    output = ClassicalRegister(1, "out")
    circuit = QuantumCircuit(QuantumRegister(1), bits, output)
    if enabled:
        circuit.x(0)
    circuit.measure(0, bits[-1])
    circuit.reset(0)
    saved = circuit.add_var("saved", expr.bit_xor(bits, 1))
    circuit.store(bits, 0)
    with circuit.if_test(expr.equal(saved, (1 << (width - 1)) | 1)):
        circuit.x(0)
    circuit.measure(0, output[0])
    expected = {f"{int(enabled)}{'0' * width}": 1}

    program = QCProgram.from_qiskit(circuit)
    assert sample(program, shots=1, seed=1) == expected
    restored = program.to_qiskit()
    assert sample(restored, shots=1, seed=1) == expected


def test_wide_qiskit_switch_target_is_rejected() -> None:
    """Do not truncate a switch selector to MLIR's index width."""
    circuit = QuantumCircuit(1, 65)
    with circuit.switch(expr.bit_xor(circuit.cregs[0], 1)) as case, case(0):
        circuit.x(0)
    with pytest.raises(RuntimeError, match="switch targets support at most 64 bits"):
        QCProgram.from_qiskit(circuit)


def test_openqasm_signed_register_ordering_exports_to_qiskit_uint_expression() -> None:
    """Encode signed register ordering with Qiskit's unsigned expressions."""
    program = QCProgram.from_openqasm_str(
        """OPENQASM 3.1;
include "stdgates.inc";
qubit[4] q;
bit[3] c;
c[0] = measure q[0];
c[1] = measure q[1];
c[2] = measure q[2];
if (int[3](c) < -1) { x q[3]; }
"""
    )

    assert "arith.cmpi slt" in program.ir
    restored = program.to_qiskit()
    reimported_program = QCProgram.from_qiskit(restored)
    assert reimported_program.is_valid
    assert reimported_program.to_qiskit() is not None

    qasm_reimported = QCProgram.from_openqasm_str(qiskit.qasm3.dumps(restored))
    assert qasm_reimported.is_valid


@pytest.mark.parametrize(
    ("comparison", "predicate"),
    [
        ("equal", "eq"),
        ("not_equal", "ne"),
        ("less", "ugt"),
        ("less_equal", "uge"),
        ("greater", "ult"),
        ("greater_equal", "ule"),
    ],
)
def test_qiskit_reversed_register_conditions_import_canonically(comparison: str, predicate: str) -> None:
    """Canonicalize Qiskit comparisons with the constant on the left."""
    circuit = QuantumCircuit(1, 3)
    with circuit.if_test(getattr(expr, comparison)(1, circuit.cregs[0])):
        circuit.x(0)

    circuit.measure(0, 0)
    histogram = sample(circuit, shots=1, seed=1)
    expected = "001" if predicate in {"ne", "ult", "ule"} else "000"
    assert histogram == {expected: 1}


def test_qiskit_store_round_trip_preserves_register_semantics() -> None:
    """Import and export bit, register, and runtime-indexed assignments."""
    data = ClassicalRegister(3, "data")
    index = ClassicalRegister(2, "index")
    circuit = QuantumCircuit(data, index)
    circuit.store(
        data[1],
        True,  # ruff: ignore[boolean-positional-value-in-call] Qiskit Store arguments are positional-only.
    )
    circuit.store(data, expr.bit_xor(data, 3))
    circuit.store(
        expr.index(data, index),
        False,  # ruff: ignore[boolean-positional-value-in-call] Qiskit Store arguments are positional-only.
    )

    program = QCProgram.from_qiskit(circuit)
    assert program.ir.count("cbit.store") == 2
    assert "cbit.write" in program.ir
    assert "cbit.read" in program.ir
    assert "arith.index_castui" in program.ir
    restored = program.to_qiskit()

    assert [instruction.operation.name for instruction in restored.data] == ["store"] * 3
    expected = (
        (
            expr.lift(restored.cregs[0][1]),
            expr.lift(
                True,  # ruff: ignore[boolean-positional-value-in-call] Qiskit expression arguments are positional-only.
            ),
        ),
        (expr.lift(restored.cregs[0]), expr.bit_xor(restored.cregs[0], 3)),
        (
            expr.index(restored.cregs[0], restored.cregs[1]),
            expr.lift(
                False,  # ruff: ignore[boolean-positional-value-in-call] Qiskit expression arguments are positional-only.
            ),
        ),
    )
    for instruction, (lvalue, rvalue) in zip(restored.data, expected, strict=True):
        assert isinstance(instruction.operation, Store)
        assert expr.structurally_equivalent(instruction.operation.lvalue, lvalue)
        assert expr.structurally_equivalent(instruction.operation.rvalue, rvalue)


def test_qiskit_store_round_trip_inside_control_flow() -> None:
    """Control-flow Store bodies share their parent's exact register."""
    register = ClassicalRegister(3, "c")
    circuit = QuantumCircuit(register)
    with circuit.if_test(expr.lift(register[0])):
        circuit.store(register, 5)

    restored = QCProgram.from_qiskit(circuit).to_qiskit()

    body = restored.data[0].operation.blocks[0]
    assert body.cregs == restored.cregs
    assert len(body.data) == 1
    operation = body.data[0].operation
    assert isinstance(operation, Store)
    assert expr.structurally_equivalent(operation.lvalue, expr.lift(body.cregs[0]))
    assert expr.structurally_equivalent(operation.rvalue, expr.lift(5, types.Uint(3)))


def test_qiskit_store_preserves_width_one_uint_contexts() -> None:
    """Cast i1 values to Uint(1) for register and index operands."""
    program = QCProgram.from_mlir_str(
        """module {
  func.func @main() -> (!cbit.reg<2>, !cbit.reg<1>) attributes {mqt.entry_point} {
    %q = qc.alloc : !qc.qubit
    %data = cbit.alloc(#cbit.init<zero>) {mqt.register_name = "data"} : !cbit.reg<2>
    %index = cbit.alloc(#cbit.init<zero>) {mqt.register_name = "index"} : !cbit.reg<1>
    %zero = arith.constant 0 : index
    %true = arith.constant true
    cbit.write %true, %index : i1, !cbit.reg<1>
    %bit = cbit.load %index[%zero] : !cbit.reg<1>
    %target = arith.index_castui %bit : i1 to index
    %false = arith.constant false
    cbit.store %false, %data[%target] : !cbit.reg<2>
    qc.dealloc %q : !qc.qubit
    return %data, %index : !cbit.reg<2>, !cbit.reg<1>
  }
}
"""
    )

    register_store, indexed_store = (item.operation for item in program.to_qiskit().data)

    assert isinstance(register_store, Store)
    assert register_store.rvalue.type == types.Uint(1)
    assert isinstance(indexed_store, Store)
    assert indexed_store.lvalue.index.type == types.Uint(1)


@pytest.mark.parametrize(("width", "mutate_index"), [(1, True), (2, True), (150, True), (65, False), (150, False)])
def test_qiskit_indexed_access_preserves_snapshots(width: int, *, mutate_index: bool) -> None:
    """Retain the index and loaded bit across writes to their source registers."""
    initial = 1 << (width - 1) if width > 64 else 0
    index_write = f"cbit.store %true, %index[%zero] : !cbit.reg<{width}>" if mutate_index else ""
    program = QCProgram.from_mlir_str(f"""module {{
  func.func @main() -> (!cbit.reg<4>, !cbit.reg<{width}>, i1, i1) attributes {{mqt.entry_point}} {{
    %q = qc.alloc : !qc.qubit
    %data = cbit.alloc(#cbit.init<zero>) {{mqt.register_name = "data"}} : !cbit.reg<4>
    %index = cbit.alloc(#cbit.init<zero>) {{mqt.register_name = "index"}} : !cbit.reg<{width}>
    %ones = arith.constant 15 : i4
    cbit.write %ones, %data : i4, !cbit.reg<4>
    %initial = arith.constant {initial} : i{width}
    cbit.write %initial, %index : i{width}, !cbit.reg<{width}>
    %old_index = cbit.read %index : !cbit.reg<{width}> -> i{width}
    %zero = arith.constant 0 : index
    %true = arith.constant true
    {index_write}
    %target = arith.index_castui %old_index : i{width} to index
    %before = cbit.load %data[%target] : !cbit.reg<4>
    %false = arith.constant false
    cbit.store %false, %data[%target] : !cbit.reg<4>
    %after = cbit.load %data[%target] : !cbit.reg<4>
    qc.dealloc %q : !qc.qubit
    return %data, %index, %before, %after : !cbit.reg<4>, !cbit.reg<{width}>, i1, i1
  }}
}}
""")
    expected = {f"01{((initial | mutate_index) << 4) | 14:0{width + 4}b}": 1}
    assert sample(program, shots=1, seed=1) == expected
    restored = program.to_qiskit()
    assert sample(restored, shots=1, seed=1) == expected
    if not mutate_index:
        qasm = qiskit.qasm3.dumps(restored)
        assert f"uint[64](uint[{width}](index))" in qasm
        # Select circuit outputs without exposing Qiskit's snapshot temporaries.
        for register in restored.cregs:
            declaration = f"bit[{register.size}] {register.name};"
            qasm = qasm.replace(declaration, f"output {declaration}")
        assert sample(QCProgram.from_openqasm_str(qasm), shots=1, seed=1) == expected


def test_width_one_uint_cast_truncates_after_qiskit_round_trip() -> None:
    """Truncate a fraction in a Float to Uint(1) cast instead of testing for nonzero."""
    program = QCProgram.from_openqasm_str(
        """OPENQASM 3.1;
qubit[2] q;
bit c;
output bit result;
x q[0];
c = measure q[0];
uint[1] truncated = uint[1](float(c) * 0.5);
if (truncated == 1) { x q[1]; }
result = measure q[1];
"""
    )

    # The circuit also returns `c`, which is 1.
    assert sample(program.to_qiskit(), shots=1, seed=1) == {"01": 1}


def test_qiskit_custom_gate_named_store_remains_a_gate() -> None:
    """Use the Store type, not its public name, to classify assignments."""
    definition = QuantumCircuit(1)
    definition.x(0)
    gate = Gate("mqt_store_test", 1, [])
    gate.definition = definition
    circuit = QuantumCircuit(1)
    circuit.append(gate, [0])
    circuit.data[0].operation.name = "store"

    assert "qc.x" in QCProgram.from_qiskit(circuit).ir


def test_openqasm_short_circuit_expression_exports_to_qiskit() -> None:
    """Export nested OpenQASM short-circuit logic through canonical scf.if."""
    program = QCProgram.from_openqasm_str(
        """OPENQASM 3.0;
include "stdgates.inc";
qubit[3] q;
bit[2] c;
c[0] = measure q[0];
c[1] = measure q[1];
if (c[0] && (c[1] || !c[0])) x q[2];
"""
    )

    assert program.ir.count("scf.if") >= 2
    restored = program.to_qiskit()
    condition = restored.data[2].operation.condition
    expected = expr.logic_and(
        restored.clbits[0],
        expr.logic_or(
            restored.clbits[1],
            expr.bit_xor(
                restored.clbits[0],
                True,  # ruff: ignore[boolean-positional-value-in-call] Qiskit expression arguments are positional-only.
            ),
        ),
    )

    assert isinstance(condition, expr.Expr)
    assert expr.structurally_equivalent(condition, expected)


def test_openqasm3_measurement_export_uses_undefined_cbit_register() -> None:
    """Represent OpenQASM 3 output initialization without poison values."""
    program = QCProgram.from_openqasm_str(
        """OPENQASM 3.0;
include "stdgates.inc";
qubit[2] q;
bit[1] c;
h q[1];
c[0] = measure q[1];
"""
    )

    assert "ub.poison" not in program.ir
    assert 'cbit.alloc(#cbit.init<undefined>) {mqt.register_name = "c"}' in program.ir
    restored = program.to_qiskit()

    assert [(register.name, len(register)) for register in restored.qregs] == [("q", 2)]
    assert [(register.name, len(register)) for register in restored.cregs] == [("c", 1)]
    assert [item.operation.name for item in restored.data] == ["h", "measure"]
    measurement = restored.data[-1]
    assert restored.find_bit(measurement.qubits[0]).index == 1
    assert restored.find_bit(measurement.clbits[0]).index == 0


@pytest.mark.parametrize("qco", [False, True])
def test_qiskit_export_preserves_boolean_output_order_and_snapshots(*, qco: bool) -> None:
    """Return measurements, retained values, and branch results beside registers."""
    program = QCProgram.from_mlir_str("""module {
  func.func @main() -> (i1, !cbit.reg<2>, i1, i1, i1, i1) attributes {mqt.entry_point} {
    %q = qc.alloc : !qc.qubit
    %data = cbit.alloc(#cbit.init<zero>) {mqt.register_name = "data"} : !cbit.reg<2>
    %zero = arith.constant 0 : index
    %true = arith.constant true
    qc.x %q : !qc.qubit
    %first = qc.measure %q : !qc.qubit -> i1 loc("first")
    cbit.store %first, %data[%zero] : !cbit.reg<2>
    %snapshot = cbit.load %data[%zero] : !cbit.reg<2> loc("saved")
    qc.x %q : !qc.qubit
    %last = qc.measure %q : !qc.qubit -> i1
    cbit.store %last, %data[%zero] : !cbit.reg<2>
    %branch = scf.if %first -> i1 {
      %inverse = arith.xori %snapshot, %true : i1
      scf.yield %inverse : i1
    } else {
      scf.yield %true : i1
    }
    qc.dealloc %q : !qc.qubit
    return %first, %data, %branch, %snapshot, %first, %true : i1, !cbit.reg<2>, i1, i1, i1, i1
  }
}
""")
    exported_program = program.to_qco() if qco else program
    restored = exported_program.to_qiskit(copy=True)

    assert sample(exported_program, shots=1, seed=1) == {"1110001": 1}
    assert sample(restored, shots=1, seed=1) == {"1110001": 1}
    assert (restored.cregs[1].name, len(restored.cregs[1])) == ("data", 2)
    assert restored.cregs[3].name == "saved"


@pytest.mark.parametrize(("value", "result_type"), [(0, "i64"), (7, "i64"), (0, '(i64 {test.output_name = "answer"})')])
def test_qiskit_export_rejects_scalar_function_result(value: int, result_type: str) -> None:
    """Numeric returns cannot be represented as Qiskit output bits."""
    program = QCProgram.from_mlir_str(
        f"""module {{
  func.func @main() -> {result_type} attributes {{mqt.entry_point}} {{
    %q = qc.alloc : !qc.qubit
    %value = arith.constant {value} : i64
    qc.dealloc %q : !qc.qubit
    return %value : i64
  }}
}}
"""
    )

    with pytest.raises(RuntimeError, match="supports only Boolean and CBit function return values"):
        program.to_qiskit()


def test_qiskit_export_rejects_mixed_scalar_and_cbit_results() -> None:
    """Reject scalar program data mixed with a public CBit result."""
    program = QCProgram.from_mlir_str(
        """module {
  func.func @main() -> (i64, !cbit.reg<1>) attributes {mqt.entry_point} {
    %q = qc.alloc : !qc.qubit
    %classical = cbit.alloc(#cbit.init<zero>) {mqt.register_name = "c"} : !cbit.reg<1>
    %zero = arith.constant 0 : i64
    qc.dealloc %q : !qc.qubit
    return %zero, %classical : i64, !cbit.reg<1>
  }
}
"""
    )

    with pytest.raises(RuntimeError, match="supports only Boolean and CBit function return values"):
        program.to_qiskit()


def test_qiskit_round_trip_groups_anonymous_clbits() -> None:
    """Represent loose Qiskit Clbits as one explicit public register."""
    circuit = QuantumCircuit(1)
    circuit.add_bits([Clbit()])
    circuit.measure(0, 0)

    program = QCProgram.from_qiskit(circuit)
    assert "cbit.alloc(#cbit.init<zero>) : !cbit.reg<1>" in program.ir
    restored = program.to_qiskit()

    assert restored.num_clbits == 1
    assert [(register.name, len(register)) for register in restored.cregs] == [("_mqt_c0", 1)]
    assert restored.count_ops() == {"measure": 1}


def test_qiskit_export_omits_unused_cbit_registers() -> None:
    """Omit internal CBit registers with no uses."""
    program = _single_qubit_program(
        [
            '%classical = cbit.alloc(#cbit.init<zero>) {mqt.register_name = "output"} : !cbit.reg<1>',
            '%internal = cbit.alloc(#cbit.init<zero>) {mqt.register_name = "internal"} : !cbit.reg<2>',
        ],
        returns_classical=True,
    )

    restored = program.to_qiskit()

    assert restored.num_clbits == 1
    assert [(register.name, len(register)) for register in restored.cregs] == [("output", 1)]


def test_qiskit_export_preserves_repeated_measurement_destinations() -> None:
    """Preserve sequential measurements that overwrite the same bit."""
    circuit = QuantumCircuit(1, 1)
    circuit.measure(0, 0)
    circuit.measure(0, 0)

    restored = QCProgram.from_qiskit(circuit).to_qiskit()

    assert restored.count_ops() == {"measure": 2}
    assert [restored.find_bit(item.clbits[0]).index for item in restored.data] == [0, 0]


def test_register_snapshot_copy() -> None:
    """A saved register value retains the measurement result across later writes."""
    program = QCProgram.from_mlir_str("""module {
  func.func @main() -> (!cbit.reg<1>, !cbit.reg<1>) attributes {mqt.entry_point} {
    %c0 = arith.constant 0 : index
    %false = arith.constant false
    %q = qc.alloc : !qc.qubit
    %first = cbit.alloc(#cbit.init<zero>) : !cbit.reg<1>
    %second = cbit.alloc(#cbit.init<zero>) : !cbit.reg<1>
    qc.x %q : !qc.qubit
    %bit = qc.measure %q : !qc.qubit -> i1
    cbit.store %bit, %first[%c0] : !cbit.reg<1>
    %snapshot = cbit.read %first : !cbit.reg<1> -> i1
    cbit.write %false, %first : i1, !cbit.reg<1>
    cbit.store %snapshot, %second[%c0] : !cbit.reg<1>
    qc.dealloc %q : !qc.qubit
    return %first, %second : !cbit.reg<1>, !cbit.reg<1>
  }
}""")
    program.cleanup()
    restored = program.to_qiskit()
    assert restored.num_clbits == 2
    assert restored.count_ops()["measure"] == 1
    assert sample(restored, shots=8, seed=1) == {"10": 8}


@pytest.mark.parametrize("branch_copies", [False, True], ids=["condition", "branch-copies"])
def test_measurement_with_local_storage(*, branch_copies: bool) -> None:
    """Local measurements supply conditions and stores in either branch."""
    consumer = (
        """%q2 = qc.alloc : !qc.qubit
    %other = cbit.alloc(#cbit.init<zero>) : !cbit.reg<1>
    %measured = qc.measure %q2 : !qc.qubit -> i1
    cbit.store %measured, %other[%c0] : !cbit.reg<1>
    %condition = cbit.load %other[%c0] : !cbit.reg<1>
    scf.if %condition {
      cbit.store %snapshot, %out[%c0] : !cbit.reg<2>
    } else {
      cbit.store %snapshot, %out[%c1] : !cbit.reg<2>
    }
    qc.dealloc %q2 : !qc.qubit"""
        if branch_copies
        else """scf.if %snapshot { qc.x %q : !qc.qubit }
    %result = qc.measure %q : !qc.qubit -> i1
    cbit.store %result, %out[%c0] : !cbit.reg<2>"""
    )
    program = QCProgram.from_mlir_str(f"""module {{
  func.func @main() -> !cbit.reg<2> attributes {{mqt.entry_point}} {{
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %q = qc.alloc : !qc.qubit
    %temporary = cbit.alloc(#cbit.init<zero>) : !cbit.reg<1>
    %out = cbit.alloc(#cbit.init<zero>) : !cbit.reg<2>
    qc.x %q : !qc.qubit
    %bit = qc.measure %q : !qc.qubit -> i1
    cbit.store %bit, %temporary[%c0] : !cbit.reg<1>
    %snapshot = cbit.read %temporary : !cbit.reg<1> -> i1
    {consumer}
    qc.dealloc %q : !qc.qubit
    return %out : !cbit.reg<2>
  }}
}}""")
    program.cleanup()
    expected = {"10" if branch_copies else "00": 1}
    assert sample(program, shots=1, seed=1) == expected
    restored = program.to_qiskit()
    assert restored.num_clbits == (4 if branch_copies else 3)
    counts = sample(restored, shots=1, seed=1)
    assert {bits[:2]: count for bits, count in counts.items()} == expected


@pytest.mark.parametrize("dynamic", [False, True])
def test_qiskit_measurement_destination_index(*, dynamic: bool) -> None:
    """Use public bits directly for static indices and copy to dynamic indices."""
    index = (
        """%initial = qc.measure %q : !qc.qubit -> i1
    cbit.store %initial, %c[%c0] : !cbit.reg<2>
    %bit = cbit.load %c[%c0] : !cbit.reg<2>
    %index = arith.index_castui %bit : i1 to index"""
        if dynamic
        else "%index = arith.addi %c0, %c0 : index"
    )
    program = QCProgram.from_mlir_str(f"""module {{
  func.func @main() -> !cbit.reg<2> attributes {{mqt.entry_point}} {{
    %c0 = arith.constant 0 : index
    %q = qc.alloc : !qc.qubit
    %c = cbit.alloc(#cbit.init<zero>) : !cbit.reg<2>
    qc.x %q : !qc.qubit
    {index}
    %result = qc.measure %q : !qc.qubit -> i1
    cbit.store %result, %c[%index] : !cbit.reg<2>
    qc.dealloc %q : !qc.qubit
    return %c : !cbit.reg<2>
  }}
}}
""")
    restored = program.to_qiskit()
    assert restored.num_clbits == (3 if dynamic else 2)
    assert restored.count_ops()["measure"] == (2 if dynamic else 1)
    assert sample(restored, shots=1, seed=1) == {"111" if dynamic else "01": 1}


@pytest.mark.parametrize("bound", [False, True])
def test_nested_custom_definitions_are_preserved(*, bound: bool) -> None:
    """Share copied nested Gates before and after binding their parameters."""
    theta = Parameter("theta")
    definition = QuantumCircuit(1, name="inner")
    definition.rx(theta, 0)
    definition.unitary(np.diag([1, 1j]), [0])
    outer_definition = QuantumCircuit(1, name="outer")
    outer_definition.append(definition.to_gate(), [0])
    outer = outer_definition.to_gate()
    circuit = QuantumCircuit(1)
    circuit.append(outer, [0])
    circuit.append(outer, [0])
    values = {theta: 0.25}
    bound_circuit = circuit.assign_parameters(values)

    program = QCProgram.from_qiskit(bound_circuit if bound else circuit)
    ir = program.ir
    assert ir.count("mqt.unitary") == 2
    assert "qc.call @inner" in ir
    assert "qc.call @outer" in ir
    restored = program.to_qiskit()
    assert restored.data[0].operation.name == "outer"
    if not bound:
        restored = restored.assign_parameters(values)
    np.testing.assert_allclose(Operator(restored).data, Operator(bound_circuit).data, atol=1e-12, rtol=0)


def test_custom_gate_definitions_are_interned_by_name_and_body() -> None:
    """Share exact copies and distinguish changes to either a rotation or a matrix."""
    circuit = QuantumCircuit(1)
    for rotation, phase in [(1.5, 1.5), (1.5 + 1e-10, 1.5), (1.5, 1.5 + 1e-5), (1.5, 1.5)]:
        definition = QuantumCircuit(1, name="shared")
        definition.rx(rotation, 0)
        definition.unitary(library.RZGate(phase).to_matrix(), [0])
        circuit.append(definition.to_gate(), [0])

    program = QCProgram.from_qiskit(circuit)
    assert program.ir.count("mqt.unitary") == 3
    restored = program.to_qiskit()
    assert [item.operation.name for item in restored.data] == ["shared"] * 4
    np.testing.assert_allclose(Operator(restored).data, Operator(circuit).data, atol=1e-12, rtol=0)


@pytest.mark.parametrize("wrapper", ["plain", "nested", "controlled", "annotated"])
def test_array_parameter_gate_definitions(wrapper: str) -> None:
    """Import array-valued gates without sending objects to the scalar C API."""
    gate = library.PermutationGate([2, 0, 1])
    if wrapper == "nested":
        definition = QuantumCircuit(3)
        definition.append(gate, [2, 0, 1])
        gate = definition.to_gate()
    elif wrapper == "controlled":
        # Qiskit requires a definition before constructing an eager control.
        definition = QuantumCircuit(3)
        definition.swap(0, 2)
        definition.swap(1, 2)
        gate.definition = definition
        gate = gate.control(1, annotated=False)
    elif wrapper == "annotated":
        gate = AnnotatedOperation(gate, [InverseModifier(), ControlModifier(1)])
    circuit = QuantumCircuit(gate.num_qubits)
    circuit.append(gate, list(reversed(range(gate.num_qubits))))

    restored = QCProgram.from_qiskit(circuit).to_qiskit()

    assert np.allclose(Operator(restored).data, Operator(circuit).data)


def test_array_parameter_definitions_remain_distinct() -> None:
    """Preserve distinct permutation patterns in the same circuit."""
    circuit = QuantumCircuit(3)
    for pattern in ([2, 0, 1], [1, 0, 2], [2, 0, 1]):
        circuit.append(library.PermutationGate(pattern), range(3))
    program = QCProgram.from_qiskit(circuit)

    assert program.ir.count("mqt.unitary") == 2
    assert np.allclose(Operator(program.to_qiskit()).data, Operator(circuit).data)


@pytest.mark.parametrize(
    "pattern",
    [(0, 1, 2, 3), (0, 1, 3, 2), (1, 0, 3, 2), (1, 2, 0, 3), (2, 0, 1, 3), (1, 2, 3, 0), (3, 0, 1, 2)],
    ids=["identity", "swap", "disjoint-swaps", "cycle3", "inverse-cycle3", "cycle4", "inverse-cycle4"],
)
def test_permutation_lowering_patterns(pattern: tuple[int, ...]) -> None:
    """Cover identity, disjoint cycles, and both orientations of long cycles."""
    circuit = QuantumCircuit(4)
    circuit.append(library.PermutationGate(list(pattern)), range(4))

    assert np.allclose(Operator(QCProgram.from_qiskit(circuit).to_qiskit()).data, Operator(circuit).data)


@pytest.mark.parametrize("pattern", [[0, 0, 2], [0, 1, 3], [-1, 1, 2]])
def test_invalid_permutation_is_rejected(pattern: list[int]) -> None:
    """Validate mutated input patterns before indexing the permutation."""
    gate = library.PermutationGate([0, 1, 2])
    gate.params[0][:] = pattern
    circuit = QuantumCircuit(3)
    circuit.append(gate, range(3))

    with pytest.raises(RuntimeError, match="permutation"):
        QCProgram.from_qiskit(circuit)


def test_array_parameter_instruction_with_classical_operands() -> None:
    """Resolve custom Instruction qubits and clbits through its definition."""
    definition = QuantumCircuit(1, 1)
    definition.x(0)
    definition.measure(0, 0)
    instruction = Instruction("array_measure", 1, 1, [np.array([1, 2])])
    instruction.definition = definition
    circuit = QuantumCircuit(2, 2)
    circuit.append(instruction, [1], [1])

    restored = QCProgram.from_qiskit(circuit).to_qiskit()

    assert restored == circuit.decompose()


def test_opaque_array_parameter_instruction_is_rejected() -> None:
    """Reject opaque object-valued operations with a catchable diagnostic."""
    circuit = QuantumCircuit(1)
    circuit.append(Instruction("opaque_array", 1, 0, [np.array([1, 2])]), [0])

    with pytest.raises(RuntimeError, match="no circuit definition"):
        QCProgram.from_qiskit(circuit)


def test_custom_gate_with_standard_name_is_not_mistranslated() -> None:
    """Classify standard gates by Qiskit identity rather than by name."""
    definition = QuantumCircuit(1)
    definition.h(0)
    custom = Gate("x", 1, [])
    custom.definition = definition
    circuit = QuantumCircuit(1)
    circuit.append(custom, [0])

    program = QCProgram.from_qiskit(circuit)
    assert "func.func private @x" in program.ir
    assert "qc.h" in program.ir
    restored = program.to_qiskit()

    assert np.allclose(Operator(restored).data, Operator(circuit).data)


def test_openqasm_standard_named_gate_preserves_definition() -> None:
    """Honor an explicit gate body instead of the implicit standard gate."""
    program = QCProgram.from_openqasm_str("OPENQASM 3; gate x q { U(0,0,0) q; } qubit q; x q;")

    assert np.allclose(Operator(program.to_qiskit()).data, np.eye(2))


def test_custom_gate_export_drops_unreferenced_functions() -> None:
    """Drop helper definitions that the exported circuit does not use."""
    program = QCProgram.from_mlir_str(
        """module {
  func.func private @unused_scalar(i32) -> i32
  func.func private @opaque(!qc.qubit)
  func.func private @unused(%q: !qc.qubit) {
    func.call @opaque(%q) : (!qc.qubit) -> ()
    return
  }
  func.func @main() attributes {mqt.entry_point} {
    return
  }
}
"""
    )

    source_ir = program.ir
    restored = program.to_qiskit(copy=True)

    assert not restored.data
    assert program.ir == source_ir


def test_diagonal_gate_with_nested_instructions() -> None:
    """Preserve phases when Qiskit wraps multiplexed rotations in an Instruction."""
    phases = [1 + 0j, 1j, -1 + 0j, -1j]
    circuit = QuantumCircuit(2)
    circuit.append(library.DiagonalGate(phases), [0, 1])

    restored = QCProgram.from_qiskit(circuit).to_qiskit()

    np.testing.assert_allclose(Operator(restored).data, np.diag(phases), atol=1e-12, rtol=0)


def test_gate_rejects_reset_inside_instruction() -> None:
    """Enforce unitarity through nested Instruction definitions."""
    inner = QuantumCircuit(1)
    inner.reset(0)
    definition = QuantumCircuit(1)
    definition.append(inner.to_instruction(), [0])
    gate = Gate("invalid", 1, [])
    gate.definition = definition
    circuit = QuantumCircuit(1)
    circuit.append(gate, [0])

    with pytest.raises(RuntimeError, match="Gate definitions"):
        QCProgram.from_qiskit(circuit)


def test_generic_instruction_with_clbits_remains_flattened() -> None:
    """Keep classical Instruction definitions outside the unitary call ABI."""
    definition = QuantumCircuit(1, 1)
    definition.measure(0, 0)
    instruction = Instruction("observe", 1, 1, [])
    instruction.definition = definition
    circuit = QuantumCircuit(1, 1)
    circuit.append(instruction, [0], [0])

    program = QCProgram.from_qiskit(circuit)
    assert "mqt.unitary" not in program.ir
    assert "qc.measure" in program.ir
    restored = program.to_qiskit()

    assert restored.data[0].operation.name == "measure"


def test_ambiguous_custom_parameter_binding_is_rejected() -> None:
    """Reject custom-definition symbols absent from the enclosing circuit."""
    z = Parameter("z")
    a = Parameter("a")
    definition = QuantumCircuit(1)
    definition.rz(z, 0)
    definition.rx(a, 0)
    gate = Gate("ambiguous", 1, [0.1, 0.2])
    gate.definition = definition
    circuit = QuantumCircuit(1)
    circuit.append(gate, [0])

    with pytest.raises(RuntimeError, match=r"parameter symbol '[az]' is not defined"):
        QCProgram.from_qiskit(circuit)


def test_custom_definition_uses_call_parameter_order_after_binding() -> None:
    """Preserve explicit custom-gate parameter order after Qiskit binds it."""
    z = Parameter("z")
    a = Parameter("a")
    definition = QuantumCircuit(1)
    definition.rz(z, 0)
    definition.rx(a, 0)
    gate = Gate("ordered", 1, [z, a])
    gate.definition = definition
    circuit = QuantumCircuit(1)
    circuit.append(gate, [0])
    circuit.assign_parameters({z: 0.1, a: 0.2}, inplace=True)

    restored = QCProgram.from_qiskit(circuit).to_qiskit()

    assert np.allclose(Operator(restored).data, Operator(circuit).data)


@pytest.mark.parametrize("modifier", [InverseModifier(), PowerModifier(0.5), ControlModifier(1)])
def test_modified_custom_definitions_round_trip(
    modifier: InverseModifier | PowerModifier | ControlModifier,
) -> None:
    """Preserve supported modifiers around reusable custom Gates."""
    definition = QuantumCircuit(1, name="custom")
    definition.h(0)
    custom = definition.to_gate()
    operation = AnnotatedOperation(custom, modifier)
    circuit = QuantumCircuit(operation.num_qubits)
    circuit.append(operation, circuit.qubits)

    program = QCProgram.from_qiskit(circuit)
    assert "qc.call @custom" in program.ir
    restored = program.to_qiskit()

    assert isinstance(restored.data[0].operation, AnnotatedOperation)
    assert restored.data[0].operation.modifiers == [modifier]
    assert np.allclose(Operator(restored).data, Operator(circuit).data)


@pytest.mark.parametrize("subclass", [False, True])
def test_import_rebound_controlled_custom_gate(*, subclass: bool) -> None:
    """Preserve a change of angle even when the free parameter stays the same."""
    theta = Parameter("theta")

    class Turn(Gate):
        def __init__(self, angle: Parameter) -> None:
            super().__init__("turn", 1, [angle])
            definition = QuantumCircuit(1)
            definition.ry(angle, 0)
            self.definition = definition

    circuit = QuantumCircuit(2)
    turn = QuantumCircuit(1, name="turn")
    turn.ry(theta, 0)
    gate = Turn(theta) if subclass else turn.to_gate()
    circuit.append(gate.control(annotated=False), [0, 1])

    rebound = circuit.assign_parameters({theta: 2 * theta})
    restored = QCProgram.from_qiskit(rebound).to_qiskit()
    expected = QuantumCircuit(2)
    expected.cry(0.46, 0, 1)
    np.testing.assert_allclose(
        Operator(restored.assign_parameters({theta: 0.23})).data, Operator(expected).data, atol=1e-12, rtol=0
    )


def test_qpy_binds_modified_custom_gate_parameters() -> None:
    """Bind the original parameter after reloading a controlled inverse with a relative phase."""
    theta = Parameter("theta")
    definition = QuantumCircuit(1, name="rx_dg")
    definition.ry(theta, 0)
    definition.global_phase = theta / 3
    circuit = QuantumCircuit(2)
    circuit.append(AnnotatedOperation(definition.to_gate(), [InverseModifier(), ControlModifier(1)]), [1, 0])

    (restored,) = qpy.load(BytesIO(compile_program(circuit, output=OutputFormat.QPY)))
    values = {theta: 0.37}
    np.testing.assert_allclose(
        Operator(restored.assign_parameters(values)).data,
        Operator(circuit.assign_parameters(values)).data,
        atol=1e-12,
        rtol=0,
    )


@pytest.mark.parametrize("name", ["rx", "rx_dg"])
def test_qpy_controls_custom_definition_with_standard_name(name: str) -> None:
    """A nested custom gate must keep its definition when inversion exposes a standard name."""
    theta = Parameter("theta")
    inner = QuantumCircuit(1, name=name)
    inner.ry(theta, 0)
    outer = QuantumCircuit(1, name="turn")
    outer.append(inner.to_gate(), [0])
    circuit = QuantumCircuit(2)
    modifiers: list[Modifier] = [ControlModifier(1)]
    if name == "rx_dg":
        modifiers.insert(0, InverseModifier())
    circuit.append(AnnotatedOperation(outer.to_gate(), modifiers), [0, 1])

    (restored,) = qpy.load(BytesIO(compile_program(circuit, output=OutputFormat.QPY)))
    expected = QuantumCircuit(2)
    expected.cry(-0.43 if name == "rx_dg" else 0.43, 0, 1)
    np.testing.assert_allclose(
        Operator(restored.assign_parameters({theta: 0.43})).data, Operator(expected).data, atol=1e-12, rtol=0
    )


def test_qpy_binds_modified_gate_in_branch() -> None:
    """Preserve parameters on a controlled custom gate inside a conditional."""
    theta = Parameter("theta")
    turn = QuantumCircuit(1, name="turn")
    turn.ry(theta, 0)
    circuit = QuantumCircuit(2, 1)
    circuit.measure(0, 0)
    with circuit.if_test((circuit.clbits[0], True)):
        circuit.append(AnnotatedOperation(turn.to_gate(), ControlModifier(1)), [0, 1])

    (restored,) = qpy.load(BytesIO(compile_program(circuit, output=OutputFormat.QPY)))
    branch = restored.assign_parameters({theta: 0.43}).data[-1].operation.blocks[0]
    expected = QuantumCircuit(2)
    expected.cry(0.43, 0, 1)
    np.testing.assert_allclose(Operator(branch).data, Operator(expected).data, atol=1e-12, rtol=0)


def test_qpy_rejects_unbindable_custom_gate_power() -> None:
    """Require binding before writing a deferred custom gate power to QPY."""
    theta = Parameter("theta")
    definition = QuantumCircuit(1, name="turn")
    definition.rx(theta, 0)
    circuit = QuantumCircuit(1)
    circuit.append(AnnotatedOperation(definition.to_gate(), PowerModifier(0.5)), [0])

    with pytest.raises(RuntimeError, match="Bind custom gate parameters"):
        compile_program(circuit, output=OutputFormat.QPY)

    bound = circuit.assign_parameters({theta: 0.43})
    (restored,) = qpy.load(BytesIO(compile_program(bound, output=OutputFormat.QPY)))
    np.testing.assert_allclose(Operator(restored).data, Operator(bound).data, atol=1e-12, rtol=0)


def test_qpy_binds_nested_gate_power_at_call_site() -> None:
    """Only parameters used by the powered call need numeric values."""
    source = """OPENQASM 3;
        include "stdgates.inc";
        input float theta;
        gate turn(a) q { rx(a) q; }
        gate half(a) q { pow(0.5) @ turn(2 * a) q; }
        gate outer(a, b) q { half(a / 2) q; ry(b) q; }
        qubit q;
        outer(0.3, theta) q;
    """
    (restored,) = qpy.load(BytesIO(compile_program(source, output=OutputFormat.QPY)))
    expected = QuantumCircuit(1)
    expected.rx(0.15, 0)
    expected.ry(0.5, 0)
    np.testing.assert_allclose(
        Operator(restored.assign_parameters({"theta": 0.5})).data, Operator(expected).data, atol=1e-12, rtol=0
    )
    with pytest.raises(RuntimeError, match="Bind custom gate parameters"):
        compile_program(source.replace("0.3, theta", "theta, 0.3"), output=OutputFormat.QPY)


@pytest.mark.parametrize(
    ("inner", "angle"),
    [("inv @ turn(0.3)", -0.3), ("pow(0.5) @ turn(0.3)", 0.15), ("pow(0.5) @ turn(a)", 0.15)],
)
def test_qpy_controls_a_gate_with_nested_modifiers(inner: str, angle: float) -> None:
    """Resolve nested annotations when a caller supplies the last powered argument."""
    source = f"""OPENQASM 3;
        include "stdgates.inc";
        input float theta;
        gate turn(a) q {{ rx(a) q; }}
        gate outer(a, b) q {{ {inner} q; ry(b) q; }}
        gate wrap(a, b) c, q {{ ctrl @ outer(a, b) c, q; }}
        qubit[2] q;
        wrap(0.3, theta) q[0], q[1];
    """
    (restored,) = qpy.load(BytesIO(compile_program(source, output=OutputFormat.QPY)))
    expected = QuantumCircuit(2)
    expected.crx(angle, 0, 1)
    expected.cry(0.43, 0, 1)
    for candidate in (restored, QCProgram.from_qiskit(restored).to_qiskit()):
        np.testing.assert_allclose(
            Operator(candidate.assign_parameters({"theta": 0.43})).data, Operator(expected).data, atol=1e-12, rtol=0
        )


def test_mixed_custom_gate_modifiers_are_canonicalized() -> None:
    """Preserve semantics while combining commuting closed controls."""
    definition = QuantumCircuit(1, name="custom")
    definition.h(0)
    source_modifiers: list[Modifier] = [
        ControlModifier(1),
        InverseModifier(),
        PowerModifier(0.5),
        ControlModifier(2),
    ]
    operation = AnnotatedOperation(definition.to_gate(), source_modifiers)
    circuit = QuantumCircuit(operation.num_qubits)
    circuit.append(operation, circuit.qubits)

    restored = QCProgram.from_qiskit(circuit).to_qiskit()
    restored_operation = restored.data[0].operation

    assert isinstance(restored_operation, AnnotatedOperation)
    assert restored_operation.modifiers == [InverseModifier(), PowerModifier(0.5), ControlModifier(3)]
    assert np.allclose(Operator(restored).data, Operator(circuit).data)


def test_symbolic_power_modifier_is_rejected() -> None:
    """Reject symbolic modifier state that Qiskit does not track or bind."""
    theta = Parameter("theta")
    operation = AnnotatedOperation(library.XGate(), PowerModifier(theta))
    circuit = QuantumCircuit(1)
    circuit.append(operation, [0])

    with pytest.raises(RuntimeError, match="power must have a finite numeric exponent"):
        QCProgram.from_qiskit(circuit)


def test_definition_failures_are_reported_before_import() -> None:
    """Reject missing and arity-mismatched instruction definitions."""
    missing = QuantumCircuit(1)
    missing.append(Gate("missing", 1, []), [0])
    with pytest.raises(RuntimeError, match="no circuit definition"):
        QCProgram.from_qiskit(missing)

    bad_arity = Gate("bad_arity", 2, [])
    bad_arity.definition = QuantumCircuit(1)
    circuit = QuantumCircuit(2)
    circuit.append(bad_arity, [0, 1])
    with pytest.raises(RuntimeError, match="does not match its definition arity"):
        QCProgram.from_qiskit(circuit)


def test_cyclic_and_excessively_nested_definitions_are_rejected() -> None:
    """Bound recursive definition traversal by cycles and depth."""
    cyclic = Gate("cyclic", 1, [])
    cyclic_definition = QuantumCircuit(1)
    cyclic_definition.append(cyclic, [0])
    cyclic.definition = cyclic_definition
    circuit = QuantumCircuit(1)
    circuit.append(cyclic, [0])
    with pytest.raises(RuntimeError, match="contain a cycle"):
        QCProgram.from_qiskit(circuit)

    leaf_definition = QuantumCircuit(1)
    leaf_definition.h(0)
    nested: Gate = leaf_definition.to_gate(label="level_0")
    for level in range(65):
        next_definition = QuantumCircuit(1)
        next_definition.append(nested, [0])
        nested = next_definition.to_gate(label=f"level_{level + 1}")
    too_deep = QuantumCircuit(1)
    too_deep.append(nested, [0])
    with pytest.raises(RuntimeError, match="nesting limit of 64"):
        QCProgram.from_qiskit(too_deep)


def test_repeated_definition_graph_remains_compact() -> None:
    """Keep a branching Gate graph compact through import and export."""
    leaf_definition = QuantumCircuit(1)
    leaf_definition.h(0)
    nested = Gate("leaf", 1, [])
    nested.definition = leaf_definition
    levels = 25
    for level in range(levels):
        definition = QuantumCircuit(1)
        definition.append(nested, [0])
        definition.append(nested, [0])
        nested = Gate(f"branch_{level}", 1, [])
        nested.definition = definition
    circuit = QuantumCircuit(1)
    circuit.append(nested, [0])

    program = QCProgram.from_qiskit(circuit)

    assert program.ir.count("mqt.unitary") == levels + 1
    assert program.ir.count("qc.call") == (2 * levels) + 1
    restored = QCProgram.from_qiskit(program.to_qiskit())
    assert restored.ir.count("mqt.unitary") == levels + 1
    assert restored.ir.count("qc.call") == (2 * levels) + 1


def test_custom_gate_export_reuses_a_long_call_chain() -> None:
    """Export repeated calls after visiting enough helpers to grow the graph."""
    functions = [
        """  func.func private @leaf(%q: !qc.qubit) attributes {mqt.unitary} {
    qc.h %q : !qc.qubit
    return
  }"""
    ]
    callee = "leaf"
    for level in range(59):
        name = f"level_{level}"
        functions.append(
            f"""  func.func private @{name}(%q: !qc.qubit) attributes {{mqt.unitary}} {{
    qc.call @{callee}(%q) : !qc.qubit
    return
  }}"""
        )
        callee = name
    functions.append(
        f"""  func.func @main() attributes {{mqt.entry_point}} {{
    %q = qc.alloc : !qc.qubit
    qc.call @{callee}(%q) : !qc.qubit
    qc.call @{callee}(%q) : !qc.qubit
    qc.dealloc %q : !qc.qubit
    return
  }}"""
    )
    program = QCProgram.from_mlir_str("module {\n" + "\n".join(functions) + "\n}\n")

    restored = program.to_qiskit()

    assert np.allclose(Operator(restored).data, np.eye(2))
    assert QCProgram.from_qiskit(restored).ir.count("mqt.unitary") == 60


def test_custom_gate_export_checks_longest_shared_call_path() -> None:
    """Reject a deep path even when its shared leaf was already visited."""
    functions = [
        """  func.func private @leaf(%q: !qc.qubit) attributes {mqt.unitary} {
    qc.h %q : !qc.qubit
    return
  }"""
    ]
    callee = "leaf"
    for level in range(64):
        name = f"level_{level}"
        functions.append(
            f"""  func.func private @{name}(%q: !qc.qubit) attributes {{mqt.unitary}} {{
    qc.call @{callee}(%q) : !qc.qubit
    return
  }}"""
        )
        callee = name
    functions.append(
        f"""  func.func @main() attributes {{mqt.entry_point}} {{
    %q = qc.alloc : !qc.qubit
    qc.call @leaf(%q) : !qc.qubit
    qc.call @{callee}(%q) : !qc.qubit
    qc.dealloc %q : !qc.qubit
    return
  }}"""
    )
    program = QCProgram.from_mlir_str("module {\n" + "\n".join(functions) + "\n}\n")

    with pytest.raises(RuntimeError, match="custom Gate calls exceed the nesting limit of 64"):
        program.to_qiskit()


def test_unnamed_custom_gate_parameters_export_without_mutation() -> None:
    """Bind local formals by position regardless of existing name metadata."""
    program = QCProgram.from_mlir_str("""module {
  func.func private @custom(%first: f64, %second: f64 {mqt.input_name = "p0"}, %q: !qc.qubit) attributes {mqt.unitary} {
    qc.rx(%first) %q : !qc.qubit
    qc.ry(%second) %q : !qc.qubit
    return
  }
  func.func @main() attributes {mqt.entry_point} {
    %q = qc.alloc : !qc.qubit
    %first = arith.constant 0.2 : f64
    %second = arith.constant 0.3 : f64
    qc.call @custom(%first, %second, %q) : f64, f64, !qc.qubit
    qc.dealloc %q : !qc.qubit
    return
  }
}
""")
    source_ir = program.ir
    expected = QuantumCircuit(1)
    expected.rx(0.2, 0)
    expected.ry(0.3, 0)

    restored = program.to_qiskit(copy=True)

    assert np.allclose(Operator(restored).data, Operator(expected).data)
    assert restored == program.to_qiskit(copy=True)
    assert program.ir == source_ir


@pytest.mark.parametrize(("cast", "angle"), [("sitofp", -1.0), ("uitofp", 255.0)])
def test_constant_integer_cast_gate_parameter(cast: str, angle: float) -> None:
    """Preserve the signedness of constant integer-to-float gate parameters."""
    program = _single_qubit_program([
        "%integer = arith.constant -1 : i8",
        f"%angle = arith.{cast} %integer : i8 to f64",
        "qc.rx(%angle) %q : !qc.qubit",
    ])

    assert program.to_qiskit().data[0].operation.params == [angle]


def test_constant_unary_custom_gate_argument_is_folded() -> None:
    """Fold constant expressions before reconstructing Python parameters."""
    program = QCProgram.from_mlir_str(
        """module {
  func.func private @custom(%theta: f64 {mqt.input_name = "theta"}, %q: !qc.qubit) attributes {mqt.unitary} {
    qc.rx(%theta) %q : !qc.qubit
    return
  }
  func.func @main() attributes {mqt.entry_point} {
    %q = qc.alloc : !qc.qubit
    %constant = arith.constant 5.000000e-01 : f64
    %angle = math.sin %constant : f64
    qc.call @custom(%angle, %q) : f64, !qc.qubit
    qc.dealloc %q : !qc.qubit
    return
  }
}
"""
    )

    restored = program.to_qiskit()

    assert restored.data[0].operation.params == [pytest.approx(np.sin(0.5))]


@pytest.mark.parametrize("cleanup", [False, True])
def test_float_castable_custom_gate_argument_keeps_its_symbol(*, cleanup: bool) -> None:
    """Preserve a live symbol through normalization and numeric binding."""
    program = QCProgram.from_mlir_str(
        """module {
  func.func private @custom(%angle: f64 {mqt.input_name = "angle"}, %q: !qc.qubit) attributes {mqt.unitary} {
    qc.rx(%angle) %q : !qc.qubit
    return
  }
  func.func @main(%theta: f64 {mqt.input_name = "theta"}) attributes {mqt.entry_point} {
    %q = qc.alloc : !qc.qubit
    %zero = arith.subf %theta, %theta : f64
    %angle = math.sin %zero : f64
    qc.call @custom(%angle, %q) : f64, !qc.qubit
    qc.dealloc %q : !qc.qubit
    return
  }
}
"""
    )

    if cleanup:
        program.cleanup()
    source_ir = program.ir
    restored = program.to_qiskit(copy=True)

    assert {parameter.name for parameter in restored.parameters} == {"theta"}
    assert restored.data[0].operation.params[0].parameters == restored.parameters

    expected = QuantumCircuit(1)
    expected.rx(0, 0)
    for theta in (-0.5, 0.0, 1.25):
        assert np.allclose(
            Operator(restored.assign_parameters({"theta": theta})).data,
            Operator(expected).data,
        )
    assert program.ir == source_ir


def test_shared_gate_body_keeps_each_calls_free_parameters() -> None:
    """Keep distinct arguments when two calls share the same optimized definition."""
    x, y, z = ParameterVector("angles", 3)
    definition = QuantumCircuit(1)
    definition.ry(y, 0)
    circuit = QuantumCircuit(1)
    for args in ([x, y], [z, y], [x + z, y]):
        gate = Gate("shared", 1, args)
        gate.definition = definition
        circuit.append(gate, [0], copy=False)

    restored = QCProgram.from_qiskit(circuit).to_qiskit()
    assert restored.data[0].operation.params == [x, y]
    assert restored.data[1].operation.params == [z, y]
    assert set(restored.data[2].operation.params) == {x, y, z}
    values = {x: 0.1, y: 0.2, z: 0.3}
    np.testing.assert_allclose(
        Operator(restored.assign_parameters(values)).data,
        Operator(circuit.assign_parameters(values)).data,
        atol=1e-12,
        rtol=0,
    )
    restored.data[0].operation.definition.x(0)
    assert restored.data[1].operation.definition.size() == definition.size() == 1


def test_distinct_custom_gate_specializations_round_trip() -> None:
    """Preserve same-named numeric and symbolic specializations."""
    theta = Parameter("theta")
    x = Parameter("x")
    y = Parameter("y")
    definition = QuantumCircuit(1, name="custom")
    definition.rx(theta, 0)
    circuit = QuantumCircuit(1)
    for actual in (0.1, 0.2, x + 0.25):
        circuit.append(definition.to_gate(parameter_map={theta: actual}), [0])
    shared = definition.to_gate(parameter_map={theta: y * 2})
    for _ in range(2):
        circuit.append(shared, [0], copy=False)

    program = QCProgram.from_qiskit(circuit)
    assert program.ir.count("mqt.unitary") == 4
    assert 'mqt.source_name = "custom"' in program.ir
    restored = program.to_qiskit()

    assert [item.operation.name for item in restored.data] == ["custom"] * 5
    values = {x: 0.3, y: -0.2}
    assert np.allclose(
        Operator(restored.assign_parameters(values)).data,
        Operator(circuit.assign_parameters(values)).data,
    )


def test_parameterized_helper_specializes_across_qiskit_round_trip() -> None:
    """Retain semantics and source names when Qiskit erases a shared ABI."""
    program = QCProgram.from_mlir_str(
        """module {
  func.func private @custom(%theta: f64 {mqt.input_name = "theta"}, %q: !qc.qubit) attributes {mqt.unitary} {
    qc.rx(%theta) %q : !qc.qubit
    return
  }
  func.func @main() attributes {mqt.entry_point} {
    %q = qc.alloc : !qc.qubit
    %first = arith.constant 1.000000e-01 : f64
    %second = arith.constant 2.000000e-01 : f64
    qc.call @custom(%first, %q) : f64, !qc.qubit
    qc.call @custom(%second, %q) : f64, !qc.qubit
    qc.dealloc %q : !qc.qubit
    return
  }
}
"""
    )

    qiskit_circuit = program.to_qiskit()
    restored_program = QCProgram.from_qiskit(qiskit_circuit)
    assert restored_program.ir.count("mqt.unitary") == 2
    assert 'mqt.source_name = "custom"' in restored_program.ir
    restored_circuit = restored_program.to_qiskit()

    assert [item.operation.name for item in restored_circuit.data] == ["custom", "custom"]
    assert np.allclose(Operator(restored_circuit).data, Operator(qiskit_circuit).data)


def test_custom_gate_in_value_list_loop_is_reused() -> None:
    """Reuse one custom Gate across a statically unrolled value-list loop."""
    leaf_definition = QuantumCircuit(1)
    leaf_definition.h(0)
    reads = 0

    class Leaf(Gate):
        @property
        @override
        def definition(self) -> QuantumCircuit:
            nonlocal reads
            reads += 1
            return leaf_definition

        @definition.setter
        @override
        def definition(self, value: QuantumCircuit | None) -> None:
            pass

    nested = Leaf("leaf", 1, [])
    circuit = QuantumCircuit(1)
    with circuit.for_loop([0, 2, 5, 9], None, None, None, None, label=None):
        circuit.append(nested, [0])

    program = QCProgram.from_qiskit(circuit)

    assert reads == 1
    assert program.ir.count("mqt.unitary") == 1
    assert program.ir.count("qc.call @leaf") == 4


def test_rejections_do_not_modify_source_circuits() -> None:
    """Reject unsupported parameters and inputs without mutation."""
    theta = Parameter("theta")
    symbolic = QuantumCircuit(1)
    symbolic.rx(theta.sign(), 0)
    symbolic_data = list(symbolic.data)
    with pytest.raises(
        RuntimeError,
        match=r"(?i)Qiskit parameter expression operation 'sign' is not supported",
    ):
        QCProgram.from_qiskit(symbolic)
    assert list(symbolic.data) == symbolic_data
    assert symbolic.parameters == {theta}

    value = expr.Var.new("value", types.Uint(8))
    runtime_input = QuantumCircuit(1, inputs=[value])
    with runtime_input.if_test(expr.equal(value, 1)):
        runtime_input.x(0)
    input_data = list(runtime_input.data)
    with pytest.raises(RuntimeError, match="runtime input"):
        QCProgram.from_qiskit(runtime_input)
    assert list(runtime_input.data) == input_data


@pytest.mark.parametrize("value", [np.inf, np.nan], ids=["infinity", "nan"])
def test_nonfinite_parameters_fail_closed_without_mutation(value: float) -> None:
    """Reject non-finite scalar parameters before changing the source circuit."""
    circuit = QuantumCircuit(1)
    circuit.rx(value, 0)
    source_data = list(circuit.data)

    with pytest.raises(RuntimeError, match="Qiskit returned a non-finite parameter"):
        QCProgram.from_qiskit(circuit)

    assert len(circuit.data) == len(source_data)
    current = circuit.data[0]
    original = source_data[0]
    assert current.operation.name == original.operation.name == "rx"
    assert current.qubits == original.qubits
    assert current.clbits == original.clbits
    assert len(current.operation.params) == 1
    assert np.isnan(current.operation.params[0]) == np.isnan(value)
    assert np.isinf(current.operation.params[0]) == np.isinf(value)


def test_complex_parameter_expression_fails_closed_without_mutation() -> None:
    """Reject a complex-valued expression before changing the source circuit."""
    theta = Parameter("theta")
    circuit = QuantumCircuit(1)
    circuit.rx(theta + 1j, 0)
    source_data = list(circuit.data)

    with pytest.raises(RuntimeError, match="parameter expressions with complex values are not supported"):
        QCProgram.from_qiskit(circuit)

    assert list(circuit.data) == source_data
    assert circuit.parameters == {theta}


def test_long_parameter_sum_round_trips() -> None:
    """Balance Qiskit addition chains without changing parameter identities or values."""
    # The unbalanced sum exceeds the adapter's 64-level depth limit.
    angles = ParameterVector("angles", 66)
    total = sum((-1 if index % 2 else 1) * angle.sin() for index, angle in enumerate(angles))
    circuit = QuantumCircuit(1)
    circuit.rz(total.cos(), 0)
    circuit.global_phase = total / 3
    result = QCProgram.from_qiskit(circuit).to_qiskit()
    assert result.parameters == circuit.parameters
    values = dict(zip(angles, np.linspace(-3, 3, len(angles)), strict=True))
    # Bind the reference in bulk instead of repeatedly substituting symbols.
    reference = QuantumCircuit(1, global_phase=(total / 3).bind_all(values))
    reference.rz(total.cos().bind_all(values), 0)
    assert np.allclose(Operator(result.assign_parameters(values)).data, Operator(reference).data)


def test_nested_phase_sum_binds_after_normalization() -> None:
    """Export a long phase sum containing a nonlinear function of earlier terms."""
    angle = Parameter("angle")
    phases = [(k * angle).sin() for k in range(1, 17)]
    phases[6] = sum(phases[1:5], start=phases[0]).sin() - 0.7
    circuit = QuantumCircuit(1, global_phase=0.27)
    for phase in phases:
        circuit.append(library.GlobalPhaseGate(phase), [])

    program = QCProgram.from_qiskit(circuit)
    program.normalize_global_phases()
    restored = program.to_qiskit()
    for value in (0.03, -1.25):
        np.testing.assert_allclose(
            Operator(restored.assign_parameters({angle: value})).data,
            Operator(circuit.assign_parameters({angle: value})).data,
            atol=1e-12,
            rtol=0,
        )


def test_excessively_nested_parameter_expression_fails_closed_without_mutation() -> None:
    """Bound parameter-expression traversal before changing the source circuit."""
    theta = Parameter("theta")
    angle: ParameterExpression = theta
    for _ in range(65):
        angle = angle.sin()
    circuit = QuantumCircuit(1)
    circuit.rz(angle, 0)
    source_data = list(circuit.data)

    with pytest.raises(RuntimeError, match="exceeds the supported 64-level nesting depth"):
        QCProgram.from_qiskit(circuit)

    assert list(circuit.data) == source_data
    assert circuit.parameters == {theta}


def test_wide_parameter_expression_respects_replay_size_without_mutation() -> None:
    """Bound a wide expression if Qiskit preserves its operation replay."""
    theta = Parameter("theta")
    angle: ParameterExpression = theta
    # Both branches expand the replay without building a long addition chain.
    for _ in range(14):
        angle = angle.sin() + angle.cos()
    circuit = QuantumCircuit(1)
    circuit.rz(angle, 0)
    source_data = list(circuit.data)

    if len(angle._qpy_replay) >= 32768:  # ruff: ignore[private-member-access]
        with pytest.raises(RuntimeError, match="exceeds the supported 32768-node size"):
            QCProgram.from_qiskit(circuit)
    else:
        result = QCProgram.from_qiskit(circuit).to_qiskit()
        assert result.parameters == {theta}
        assert np.allclose(
            Operator(result.assign_parameters({theta: 0.1})).data,
            Operator(circuit.assign_parameters({theta: 0.1})).data,
        )

    assert list(circuit.data) == source_data
    assert circuit.parameters == {theta}


@pytest.mark.parametrize("register", [QuantumRegister(0, "q"), ClassicalRegister(0, "c")])
def test_empty_register_import(register: QuantumRegister | ClassicalRegister) -> None:
    """Diagnose an empty declaration before resolving the first register bit."""
    with pytest.raises(RuntimeError, match="MQT Core does not support empty"):
        QCProgram.from_qiskit(QuantumCircuit(register))


@pytest.mark.parametrize("resource", ["quantum", "classical"])
@pytest.mark.parametrize("layout", ["alias", "interleaved"])
def test_noncanonical_register_membership(resource: str, layout: str) -> None:
    """Keep ordered views and resolve shared qubits and Clbits by circuit position."""
    bit_type = Qubit if resource == "quantum" else Clbit
    register_type = QuantumRegister if resource == "quantum" else ClassicalRegister
    bits = [bit_type() for _ in range(3)]
    if layout == "alias":
        first = register_type(bits=bits[:2], name="first")
        second = register_type(bits=bits[1:], name="second")
    else:
        first = register_type(bits=[bits[2], bits[0]], name="first")
        second = register_type(bits=[bits[1]], name="second")
    circuit = QuantumCircuit()
    if resource == "classical":
        circuit.add_register(QuantumRegister(2, "q"))
    circuit.add_bits(bits)
    circuit.add_register(first)
    circuit.add_register(second)
    if resource == "quantum":
        circuit.x(first[1])
        circuit.cx(second[0], first[0])
    else:
        circuit.x(0)
        circuit.measure(0, first[1])
        with circuit.if_test((second, 1) if layout == "alias" else (first, 2)):
            circuit.x(1)
        circuit.measure(1, second[-1])

    imported = QCProgram.from_qiskit(circuit)
    restored = QCProgram.from_mlir_str(imported.ir).to_qco().to_qc().to_qiskit()
    assert (restored.num_qubits, restored.num_clbits) == (circuit.num_qubits, circuit.num_clbits)
    registers = restored.qregs if resource == "quantum" else restored.cregs
    assert [reg.name for reg in registers] == ["first", "second"]
    for original, returned in zip((first, second), registers, strict=True):
        assert [restored.find_bit(b).index for b in returned] == [circuit.find_bit(b).index for b in original]
    if resource == "quantum":
        assert Operator(restored).equiv(Operator(circuit))
    else:
        expected = {"110" if layout == "alias" else "011": 1}
        assert sample(imported, shots=1, seed=1) == expected
        assert sample(restored, shots=1, seed=1) == expected
        assert sample(imported.to_openqasm3(), shots=1, seed=1) == expected


def test_classical_views_share_bits_and_leave_uncovered_bits_loose() -> None:
    """Two names can refer to the same selection without claiming the other bits."""
    circuit = QuantumCircuit(1)
    circuit.add_bits([Clbit(), Clbit(), Clbit()])
    for name in ("left", "right"):
        circuit.add_register(ClassicalRegister(bits=circuit.clbits[::-2], name=name))
    circuit.measure(0, 1)
    restored = qpy.load(BytesIO(compile_program(circuit, output=OutputFormat.QPY)))[0]
    assert restored.num_clbits == 3
    assert [reg.name for reg in restored.cregs] == ["left", "right"]
    assert all(list(reg) == restored.clbits[::-2] for reg in restored.cregs)
    assert restored.data[0].clbits == (restored.clbits[1],)


def test_ordered_registers_after_loose_clbits_keep_their_storage() -> None:
    """A register that follows loose bits keeps its name and whole-register condition."""
    circuit = QuantumCircuit(2)
    circuit.add_bits([Clbit()])
    control = ClassicalRegister(2, "control")
    circuit.add_register(control)
    circuit.x(0)
    circuit.measure(0, control[1])
    with circuit.if_test((control, 2)):
        circuit.x(1)
    circuit.measure(1, 0)

    program = QCProgram.from_qiskit(circuit)
    restored = QCProgram.from_mlir_str(program.ir).to_qco().to_qc().to_qiskit()
    assert restored.num_clbits == 3
    register = restored.cregs[-1]
    assert register.name == "control"
    assert [restored.find_bit(bit).index for bit in register] == [1, 2]
    branch = next(item.operation for item in restored.data if item.operation.name == "if_else")
    assert expr.structurally_equivalent(branch.condition, expr.equal(register, 2))
    assert "bit[2] control;" in program.to_openqasm3().source
    assert sample(restored, shots=1, seed=1) == {"101": 1}


@pytest.mark.parametrize(
    ("write", "expected"), [("copy", "011"), ("invert", "110"), ("indexed", "010"), ("literal", "100")]
)
def test_classical_view_store_snapshots_aliased_inputs(write: str, expected: str) -> None:
    """Writing one member must not change the source or index of the same assignment."""
    circuit = QuantumCircuit(1)
    circuit.add_bits([Clbit(), Clbit(), Clbit()])
    source = ClassicalRegister(bits=circuit.clbits[:2], name="source")
    destination = ClassicalRegister(bits=circuit.clbits[1:], name="destination")
    index = ClassicalRegister(bits=[destination[0]], name="index")
    circuit.add_register(source, destination, index)
    if write == "copy":
        circuit.x(0)
        circuit.measure(0, source[0])
        circuit.store(destination, source)
    elif write == "invert":
        circuit.store(destination, expr.bit_not(source))
    else:
        circuit.store(
            expr.index(destination, index if write == "indexed" else 1),
            True,  # ruff: ignore[boolean-positional-value-in-call] Qiskit Store arguments are positional-only.
        )

    program = QCProgram.from_qiskit(circuit)
    restored = program.to_qco().to_qc().to_qiskit()
    assert restored.num_clbits == 3
    if write == "copy":
        assert restored.num_vars == 0
    if write == "invert":
        assert restored.num_vars <= 1  # Share the packed expression across destination bits.
    assert sample(restored, shots=1, seed=1) == {expected: 1}


@pytest.mark.parametrize(("width", "destination"), [(64, 1), (4096, 0)])
def test_register_copy_reuses_one_bit_for_disjoint_cycles(width: int, destination: int) -> None:
    """Bound scratch space even when a packed reversal would exceed the expression limit."""
    circuit = QuantumCircuit(1, width)
    reverse = ClassicalRegister(bits=circuit.clbits[::-1], name="reverse")
    circuit.add_register(reverse)
    circuit.x(0)
    circuit.measure(0, 0)
    circuit.store(circuit.cregs[destination], circuit.cregs[1 - destination])
    restored = QCProgram.from_qiskit(circuit).to_qco().to_qc().to_qiskit()
    assert restored.num_vars <= 1
    assert sample(restored, shots=1, seed=1) == {"1" + "0" * (width - 1): 1}


def test_index_uses_saved_shift_after_register_overwrite() -> None:
    """An indexed read and a comparison must see the same saved value."""
    circuit = QuantumCircuit(0, 2)
    reg = circuit.cregs[0]
    circuit.store(reg, 2)
    saved = circuit.add_var("saved", expr.shift_right(reg, 1))
    circuit.store(reg, 0)
    circuit.store(reg[0], expr.index(saved, 0))
    circuit.store(reg[1], expr.equal(saved, 1))
    assert sample(QCProgram.from_qiskit(circuit).to_qiskit(), shots=1, seed=1) == {"11": 1}


def test_classical_view_across_returned_allocations() -> None:
    """Resolve views in output order without shifting named register references."""
    program = QCProgram.from_mlir_str("""module {
  func.func @main() -> (!cbit.reg<2>, !cbit.reg<1>) attributes {mqt.entry_point} {
    %a = cbit.alloc(#cbit.init<zero>) {mqt.register_name = "a", mqt.register_views = [
      #mqt.register_view<"cross", [0] at [0] of 2>]} : !cbit.reg<1>
    %b = cbit.alloc(#cbit.init<zero>) {mqt.register_views = [
      #mqt.register_view<"cross", [1] at [1] of 2>,
      #mqt.register_view<"both", [0, 1]>]} : !cbit.reg<2>
    %one = arith.constant 1 : i2
    cbit.write %one, %b : i2, !cbit.reg<2>
    return %b, %a : !cbit.reg<2>, !cbit.reg<1>
  }
}""")
    restored = program.to_qco().to_qc().to_qiskit()
    assert [(reg.name, [restored.find_bit(b).index for b in reg]) for reg in restored.cregs] == [
        ("a", [2]),
        ("cross", [2, 1]),
        ("both", [0, 1]),
    ]
    assert expr.structurally_equivalent(restored.data[0].operation.lvalue, expr.lift(restored.cregs[2]))


def test_register_view_across_allocations() -> None:
    """Remap complete OpenQASM views and omit the alias that loses its idle member."""
    program = QCProgram.from_openqasm_str("""OPENQASM 3.1;
        qubit[3] q;
        qubit[1] r;
        qubit[1] idle;
        let reverse = q[2:-2:0];
        let cross = reverse[0] ++ r ++ reverse[1];
        let other = q[2];
        let removed = q[0] ++ idle;
        let repeated = r ++ r;
        x cross[2];
        y other;
        if (true) {
            let local = repeated[1];
            z local;
        }
    """)

    def registers(circuit: QuantumCircuit) -> list[tuple[str, list[int]]]:
        return [(reg.name, [circuit.find_bit(q).index for q in reg]) for reg in circuit.qregs]

    restored = QCProgram.from_mlir_str(program.ir).to_qco().to_qc().to_qiskit()
    assert registers(restored) == [
        ("q", [0, 1, 2]),
        ("r", [3]),
        ("idle", [4]),
        ("reverse", [2, 0]),
        ("cross", [2, 3, 0]),
        ("other", [2]),
        ("removed", [0, 4]),
    ]
    compact = compile_program(program, output=OutputFormat.QCO_OPTIMIZED).to_qc().to_qiskit()
    assert registers(compact) == [("q", [0, 1]), ("r", [2]), ("reverse", [1, 0]), ("cross", [1, 2, 0]), ("other", [1])]
    expected = QuantumCircuit(3)
    expected.x(0)
    expected.y(1)
    expected.z(2)
    assert Operator(compact).equiv(Operator(expected))


def test_nested_structured_control_and_bound_loop_parameter() -> None:
    """Round-trip structured control while keeping induction values lexical."""
    circuit = QuantumCircuit(2, 2)
    with circuit.for_loop(range(1, 5, 2), None, None, None, None, label=None) as iteration:
        with circuit.if_test((circuit.clbits[0], False)) as else_:
            circuit.ry(iteration, 1)
        with else_:
            circuit.rz(iteration, 1)
    with circuit.while_loop((circuit.cregs[0], 0), None, None, None, label=None):
        circuit.measure(0, 0)
    with circuit.switch(circuit.cregs[0], None, None, None, label=None) as case:
        with case(0, 1):
            circuit.x(0)
        with case(case.DEFAULT):
            circuit.z(1)

    program = compile_program(circuit, output=OutputFormat.QC)
    source = program.ir

    assert "scf.for" in program.ir
    assert "scf.if" in program.ir
    assert "scf.while" in program.ir
    assert "scf.index_switch" in program.ir
    restored = program.to_qiskit(copy=True)

    assert program.ir == source
    assert [instruction.operation.name for instruction in restored.data] == [
        "for_loop",
        "while_loop",
        "switch_case",
    ]
    loop = restored.data[0].operation
    loop_parameter = loop.params[1]
    loop_body = loop.blocks[0]
    branch = loop_body.data[0].operation
    assert branch.name == "if_else"
    assert branch.blocks[0].data[0].operation.params[0].uuid == loop_parameter.uuid
    assert branch.blocks[1].data[0].operation.params[0].uuid == loop_parameter.uuid
    switch_cases = list(restored.data[2].operation.cases_specifier())
    assert [labels for labels, _ in switch_cases] == [(0,), (1,), (CASE_DEFAULT,)]
    assert [[instruction.operation.name for instruction in body.data] for _, body in switch_cases] == [
        ["x"],
        ["x"],
        ["z"],
    ]
    QCProgram.from_qiskit(restored)


@pytest.mark.parametrize("capability", ["multiway-branching", "forward-branching", None])
def test_classical_switch_compiles_for_selected_payload_capabilities(capability: str | None) -> None:
    """Preserve, lower, or reject a live imported classical switch."""
    circuit = QuantumCircuit(1, 2)
    circuit.h(0)
    circuit.measure(0, 0)
    circuit.h(0)
    circuit.measure(0, 1)
    with circuit.switch(circuit.cregs[0], None, None, None, label=None) as case:
        with case(0):
            circuit.store(circuit.cregs[0], expr.lift(3, types.Uint(2)))
        with case(1):
            circuit.store(circuit.cregs[0], expr.lift(2, types.Uint(2)))
        with case(case.DEFAULT):
            circuit.store(circuit.cregs[0], expr.lift(0, types.Uint(2)))
    original = circuit.copy()
    program = QCProgram.from_qiskit(circuit).to_qco()
    assert "scf.index_switch" in program.ir

    target = CompilerTarget(
        1,
        connectivity=CompilerTarget.Connectivity.all_to_all(),
        native_operations=CompilerTarget.NativeOperations.unrestricted(),
    )
    payload = PayloadSpecification(
        PayloadFormat("qir", "2.1.0", "adaptive", PayloadEncoding.BINARY),
        [ProgramCapability(capability)] if capability is not None else [],
        optional_capabilities_known=True,
    )
    environment = TargetEnvironment(target, payload)
    if capability is None:
        with pytest.raises(RuntimeError, match=r"failed to legalize operation 'scf\.index_switch'"):
            program.compile_for_target(environment)
    else:
        program.compile_for_target(environment)
        assert program.is_valid
        assert ("scf.index_switch" in program.ir) is (capability == "multiway-branching")
        assert ("scf.if" in program.ir) is (capability == "forward-branching")
    assert circuit == original


def test_control_flow_and_controlled_unitary_preserve_instruction_order() -> None:
    """Keep both deferred instruction kinds at their original positions."""
    circuit = QuantumCircuit(2, 1)
    circuit.h(0)
    controlled = library.UnitaryGate(np.asarray([[0.0, 1.0], [1.0, 0.0]])).control(1)
    with circuit.if_test((circuit.clbits[0], True)):
        circuit.append(controlled, [0, 1])
    circuit.z(1)

    restored = QCProgram.from_qiskit(circuit).to_qiskit()

    assert [instruction.operation.name for instruction in restored.data] == ["h", "if_else", "z"]
    body_operation = restored.data[1].operation.blocks[0].data[0].operation
    assert isinstance(body_operation, AnnotatedOperation)
    assert isinstance(body_operation.modifiers[0], ControlModifier)


@pytest.mark.parametrize("num_clbits", [3, 64])
def test_root_register_expression_and_nested_condition_preserve_captures(num_clbits: int) -> None:
    """Keep root-register metadata in nested block conditions."""
    circuit = QuantumCircuit(
        QuantumRegister(1, "q"), ClassicalRegister(1, "flag"), ClassicalRegister(num_clbits, "bits")
    )
    condition = expr.logic_and(expr.equal(circuit.cregs[1], 5), circuit.clbits[0])
    with circuit.if_test(condition), circuit.if_test((circuit.cregs[1], 2)):
        circuit.x(0)

    restored = QCProgram.from_qiskit(circuit).to_qiskit()

    outer = restored.data[0].operation
    assert isinstance(outer.condition, expr.Expr)
    outer_variables = {variable.var for variable in expr.iter_vars(outer.condition)}
    assert outer_variables == {restored.cregs[1], restored.clbits[0]}
    body = outer.blocks[0]
    assert body.cregs == restored.cregs
    inner = body.data[0].operation
    assert isinstance(inner.condition, expr.Expr)
    assert {variable.var for variable in expr.iter_vars(inner.condition)} == {body.cregs[1]}


@pytest.mark.parametrize(("phase", "expected_phases"), [(0.0, 0), (0.25, 4), (Parameter("theta"), 4)])
def test_import_global_phase(phase: float | Parameter, expected_phases: int) -> None:
    """Import nonzero and symbolic phases in root circuits and nested bodies."""
    body = QuantumCircuit(1, global_phase=phase)
    body.x(0)
    circuit = QuantumCircuit(1, 1, global_phase=phase)
    circuit.x(0)
    circuit.append(body.to_gate(), [0])
    circuit.append(body.to_instruction(), [0])
    circuit.if_test((circuit.clbits[0], False), body, circuit.qubits, [])

    program = QCProgram.from_qiskit(circuit)

    assert program.operation_counts().get("qc.gphase", 0) == expected_phases


def test_control_flow_blocks_keep_registers_and_own_global_phase() -> None:
    """Keep exact parent resources without copying parent instructions or phase."""
    registers = [ClassicalRegister(1, f"c{index}") for index in range(8)]
    circuit = QuantumCircuit(QuantumRegister(1, "q"), *registers, global_phase=0.25)
    circuit.h(0)
    body = circuit.copy_empty_like()
    body.global_phase = 0.5
    body.x(0)
    circuit.if_test((registers[-1], 0), body, circuit.qubits, circuit.clbits)

    program = QCProgram.from_qiskit(circuit)
    original_ir = program.ir
    restored = program.to_qiskit(copy=True)
    restored_body = restored.data[-1].operation.blocks[0]

    assert program.ir == original_ir
    assert restored.global_phase == pytest.approx(0.25)
    assert restored_body.global_phase == pytest.approx(0.5)
    assert [item.operation.name for item in restored_body.data] == ["x"]
    assert restored_body.qubits == restored.qubits
    assert restored_body.clbits == restored.clbits
    assert restored_body.qregs == restored.qregs
    assert restored_body.cregs == restored.cregs


def test_repeated_cbit_uint_expression_falls_back_to_expression_tree() -> None:
    """Do not misidentify repeated source bits as a packed classical register."""
    program = _single_qubit_program(
        [
            '%classical = cbit.alloc(#cbit.init<zero>) {mqt.register_name = "c"} : !cbit.reg<1>',
            "%zero = arith.constant 0 : index",
            "%one = arith.constant 1 : i2",
            "%three = arith.constant 3 : i2",
            "%bit = cbit.load %classical[%zero] : !cbit.reg<1>",
            "%wide = arith.extui %bit : i1 to i2",
            "%shifted = arith.shli %wide, %one : i2",
            "%repeated = arith.ori %wide, %shifted : i2",
            "%condition = arith.cmpi eq, %repeated, %three : i2",
            "scf.if %condition {",
            "  qc.x %q : !qc.qubit",
            "}",
        ],
        returns_classical=True,
    )

    restored = program.to_qiskit()

    condition = restored.data[0].operation.condition
    assert isinstance(condition, expr.Expr)
    assert {variable.var for variable in expr.iter_vars(condition)} == {restored.clbits[0]}


def test_zero_qubit_cbit_only_control_flow_round_trip() -> None:
    """Round-trip CBit-only structured control without allocating qubits."""
    program = QCProgram.from_mlir_str(
        """module {
  func.func @main() -> !cbit.reg<1> attributes {mqt.entry_point} {
    %classical = cbit.alloc(#cbit.init<zero>) {mqt.register_name = "c"} : !cbit.reg<1>
    %zero = arith.constant 0 : index
    %phase = arith.constant 0.0 : f64
    qc.gphase(%phase)
    %condition = cbit.load %classical[%zero] : !cbit.reg<1>
    scf.if %condition {
    }
    return %classical : !cbit.reg<1>
  }
}
"""
    )

    restored = program.to_qiskit()

    assert restored.num_qubits == 0
    assert restored.num_clbits == 1
    assert len(restored.data) == 0
    assert sample(restored, shots=1, seed=1) == {"0": 1}


def _single_qubit_program(operations: list[str], *, arguments: str = "", returns_classical: bool = False) -> QCProgram:
    """Wrap operations in a one-qubit QC entry function.

    Returns:
        The parsed QC program.
    """
    result_type = " -> !cbit.reg<1>" if returns_classical else ""
    return_value = " %classical : !cbit.reg<1>" if returns_classical else ""
    lines = [
        "module {",
        f"  func.func @main({arguments}){result_type} attributes {{mqt.entry_point}} {{",
        "    %q = qc.alloc : !qc.qubit",
    ]
    lines.extend(f"    {operation}" for operation in operations)
    lines.extend([
        "    qc.dealloc %q : !qc.qubit",
        f"    return{return_value}",
        "  }",
        "}",
    ])
    return QCProgram.from_mlir_str("\n".join(lines))


@pytest.mark.parametrize(
    ("values", "expected"),
    [(range(5, -2, -2), [5, 3, 1, -1]), (range(3, 3, -1), [])],
    ids=["negative-step", "zero-iterations"],
)
def test_for_loop_range_edges_round_trip(values: range, expected: list[int]) -> None:
    """Preserve descending induction values and empty iteration sets."""
    circuit = QuantumCircuit(1)
    with circuit.for_loop(values, None, None, None, None, label=None) as iteration:
        circuit.rx(iteration, 0)

    restored = QCProgram.from_qiskit(circuit).to_qiskit()

    loop = restored.data[0].operation
    assert loop.name == "for_loop"
    assert list(loop.params[0]) == expected
    assert loop.blocks[0].data[0].operation.params[0].uuid == loop.params[1].uuid


@pytest.mark.parametrize("use_index", [False, True])
def test_range_loop_with_conditional_break(*, use_index: bool) -> None:
    """Keep lexical gate angles and stop at the first successful measurement."""
    circuit = QuantumCircuit(1, 1)
    index = Parameter("i")
    with circuit.for_loop(range(5), index, None, None, None, label=None):
        if use_index:
            circuit.rx(np.pi * index, 0)
        else:
            circuit.x(0)
        circuit.measure(0, 0)
        with circuit.if_test((circuit.clbits[0], True)):
            circuit.break_loop()

    exported = QCProgram.from_qiskit(circuit).to_qiskit()
    payload = compile_program(circuit, output=OutputFormat.QPY)
    restored = qpy.load(BytesIO(payload))[0]
    for result in (exported, restored):
        # Guarding every remaining iteration gives the same samples.
        assert circuit_to_dag(result).count_ops(recurse=True)["break_loop"] == 1
        assert sample(result, shots=2, seed=1) == {"1": 2}


@pytest.mark.parametrize("skip_tail", [False, True])
def test_compiled_descending_loop_parameter(*, skip_tail: bool) -> None:
    """Preserve the induction values after simplifying a negative unit stride."""
    circuit = QuantumCircuit(1, 1)
    with circuit.for_loop(range(4, 1, -1), None, None, None, None, label=None) as index:
        circuit.rx(np.pi * index, 0)
        if skip_tail:
            circuit.continue_loop()
            circuit.x(0)
    circuit.measure(0, 0)

    payload = compile_program(circuit, output=OutputFormat.QPY)
    restored = qpy.load(BytesIO(payload))[0]
    assert list(restored.data[0].operation.params[0]) == [4, 3, 2]
    assert sample(restored, shots=2, seed=1) == {"1": 2}


@pytest.mark.parametrize(("lower", "upper", "count"), [(-2, 1, 0), (1, -2, 253)])
def test_unsigned_for_loop_trip_count(lower: int, upper: int, count: int) -> None:
    """Compare i8 bounds as unsigned integers when exporting a counted loop."""
    program = _single_qubit_program([
        f"%lower = arith.constant {lower} : i8",
        f"%upper = arith.constant {upper} : i8",
        "%step = arith.constant 1 : i8",
        "scf.for unsigned %i = %lower to %upper step %step : i8 {",
        "  qc.x %q : !qc.qubit",
        "}",
    ])

    loop = program.to_qiskit().data[0].operation
    assert len(loop.params[0]) == count


def test_for_loop_affine_projection_checks_the_fused_result() -> None:
    """Accept a fitting affine value whose intermediate product overflows."""
    program = _single_qubit_program([
        "%lower = arith.constant -2 : index",
        "%upper = arith.constant -1 : index",
        "%step = arith.constant 1 : index",
        "%maximum = arith.constant 9223372036854775807 : i64",
        "scf.for %iteration = %lower to %upper step %step {",
        "  %integer = arith.index_cast %iteration : index to i64",
        "  %scaled = arith.muli %integer, %maximum : i64",
        "  %shifted = arith.addi %scaled, %maximum : i64",
        "  %parameter = arith.sitofp %shifted : i64 to f64",
        "  qc.rz(%parameter) %q : !qc.qubit",
        "}",
    ])

    loop = program.to_qiskit().data[0].operation

    assert list(loop.params[0]) == [-9223372036854775807]
    assert loop.blocks[0].data[0].operation.params[0].uuid == loop.params[1].uuid


def test_empty_for_loop_ignores_unrepresentable_projection() -> None:
    """Keep an empty loop even when its unused projection has a zero step."""
    program = _single_qubit_program([
        "%lower = arith.constant 1 : index",
        "%upper = arith.constant 0 : index",
        "%step = arith.constant 1 : index",
        "%zero = arith.constant 0 : i64",
        "scf.for %iteration = %lower to %upper step %step {",
        "  %integer = arith.index_cast %iteration : index to i64",
        "  %scaled = arith.muli %integer, %zero : i64",
        "  %parameter = arith.sitofp %scaled : i64 to f64",
        "  qc.rz(%parameter) %q : !qc.qubit",
        "}",
    ])

    loop = program.to_qiskit().data[0].operation

    assert list(loop.params[0]) == []


def test_nested_for_loop_induction_values_remain_lexically_scoped() -> None:
    """Keep nested induction variables distinct while retaining outer captures."""
    circuit = QuantumCircuit(1)
    with circuit.for_loop(range(2), None, None, None, None, label=None) as outer:
        circuit.rz(outer, 0)
        with circuit.for_loop(range(4, 0, -2), None, None, None, None, label=None) as inner:
            circuit.rx(inner, 0)
        circuit.ry(outer, 0)

    restored = QCProgram.from_qiskit(circuit).to_qiskit()

    outer_loop = restored.data[0].operation
    outer_body = outer_loop.blocks[0]
    inner_loop = outer_body.data[1].operation
    outer_parameter = outer_loop.params[1]
    inner_parameter = inner_loop.params[1]
    assert outer_parameter.uuid != inner_parameter.uuid
    assert outer_body.data[0].operation.params[0].uuid == outer_parameter.uuid
    assert outer_body.data[2].operation.params[0].uuid == outer_parameter.uuid
    assert inner_loop.blocks[0].data[0].operation.params[0].uuid == inner_parameter.uuid


def test_generated_loop_parameter_name_avoids_free_symbol_collision() -> None:
    """Choose a loop symbol name distinct from every free program input."""
    free = Parameter("_mqt_loop_0")
    circuit = QuantumCircuit(1)
    circuit.rz(free, 0)
    with circuit.for_loop(range(2), None, None, None, None, label=None) as iteration:
        circuit.rx(iteration, 0)

    restored = compile_program(circuit)

    assert restored.data[0].operation.params[0].name == "_mqt_loop_0"
    loop = restored.data[1].operation
    assert loop.params[1].name == "_mqt_loop_1"
    assert loop.blocks[0].data[0].operation.params[0].uuid == loop.params[1].uuid


@pytest.mark.parametrize(
    "dead_use",
    ["", "%unused = math.sin %parameter : f64"],
    ids=["direct", "transitive"],
)
def test_dead_for_loop_parameter_projection_is_ignored(dead_use: str) -> None:
    """Omit a loop symbol whose projection has no emitted parameter use."""
    program = _single_qubit_program([
        "%lower = arith.constant 0 : index",
        "%upper = arith.constant 2 : index",
        "%step = arith.constant 1 : index",
        "scf.for %iteration = %lower to %upper step %step {",
        "  %integer = arith.index_cast %iteration : index to i64",
        "  %parameter = arith.sitofp %integer : i64 to f64",
        f"  {dead_use}",
        "  qc.x %q : !qc.qubit",
        "}",
    ])

    restored = program.to_qiskit()

    loop = restored.data[0].operation
    assert loop.name == "for_loop"
    assert loop.params[1] is None
    assert loop.blocks[0].count_ops() == {"x": 1}


def test_switch_case_label_width_is_preflighted() -> None:
    """Reject a switch label that cannot fit its one-bit target."""
    program = _single_qubit_program(
        [
            '%classical = cbit.alloc(#cbit.init<zero>) {mqt.register_name = "c"} : !cbit.reg<1>',
            "%zero = arith.constant 0 : index",
            "%bit = cbit.load %classical[%zero] : !cbit.reg<1>",
            "%index = arith.index_castui %bit : i1 to index",
            "scf.index_switch %index",
            "case 2 {",
            "  qc.x %q : !qc.qubit",
            "  scf.yield",
            "}",
            "default {",
            "  scf.yield",
            "}",
        ],
        returns_classical=True,
    )
    with pytest.raises(RuntimeError, match="case label 2 does not fit the 1-bit target"):
        program.to_qiskit()


def test_constant_index_switch_exports() -> None:
    """Lift a direct constant index selector into a Qiskit Uint expression."""
    program = _single_qubit_program([
        "%selector = arith.constant 0 : index",
        "scf.index_switch %selector",
        "case 0 {",
        "  qc.x %q : !qc.qubit",
        "  scf.yield",
        "}",
        "default {",
        "  qc.z %q : !qc.qubit",
        "  scf.yield",
        "}",
    ])

    restored = program.to_qiskit()
    switch = restored.data[0].operation
    expected = expr.lift(0, types.Uint(64))
    assert isinstance(switch.target, expr.Expr)
    assert expr.structurally_equivalent(switch.target, expected)
    assert [labels for labels, _ in switch.cases_specifier()] == [(0,), (CASE_DEFAULT,)]


@pytest.mark.parametrize("foldable", [False, True])
def test_shared_expression_dag_expansion_is_bounded(*, foldable: bool) -> None:
    """Simplify idempotent trees; retain the size bound for repeated squaring."""
    operations = [
        '%classical = cbit.alloc(#cbit.init<zero>) {mqt.register_name = "c"} : !cbit.reg<1>',
        "%zero = arith.constant 0 : i64",
        "%bit = cbit.read %classical : !cbit.reg<1> -> i1",
        "%value0 = arith.extui %bit : i1 to i64",
    ]
    operation = "andi" if foldable else "muli"
    operations.extend(
        f"%value{index} = arith.{operation} %value{index - 1}, %value{index - 1} : i64" for index in range(1, 15)
    )
    operations.extend([
        "%condition = arith.cmpi ne, %value14, %zero : i64",
        "scf.if %condition { qc.x %q : !qc.qubit }",
    ])
    program = _single_qubit_program(operations, returns_classical=True)
    source_ir = program.ir
    if foldable:
        assert program.to_qiskit(copy=True).count_ops() == {"if_else": 1}
    else:
        with pytest.raises(RuntimeError, match="size limit of 16384 nodes"):
            program.to_qiskit(copy=True)
    assert program.ir == source_ir


@pytest.mark.parametrize("initial", [False, True])
def test_export_expression_depth_is_bounded(*, initial: bool) -> None:
    """Split a deep runtime expression into bounded intermediate values."""
    operations = [
        '%classical = cbit.alloc(#cbit.init<zero>) {mqt.register_name = "c"} : !cbit.reg<1>',
        "%zero = arith.constant 0 : index",
        f"%initial = arith.constant {str(initial).lower()}",
        "cbit.store %initial, %classical[%zero] : !cbit.reg<1>",
        "%value0 = cbit.load %classical[%zero] : !cbit.reg<1>",
        "%measured = qc.measure %q : !qc.qubit -> i1",
    ]
    for index in range(1, 65, 2):
        operations.extend([
            f"%value{index} = arith.xori %value{index - 1}, %measured : i1",
            f"%value{index + 1} = arith.andi %value{index}, %value0 : i1",
        ])
    operations.extend([
        "scf.if %value64 { qc.x %q : !qc.qubit }",
        "%final = qc.measure %q : !qc.qubit -> i1",
        "cbit.store %final, %classical[%zero] : !cbit.reg<1>",
    ])
    program = _single_qubit_program(operations, returns_classical=True)

    restored = program.to_qiskit()
    # The exporter adds a second bit for the measured zero.
    assert sample(restored, shots=1, seed=1) == {f"{int(initial)}0": 1}


def test_general_boolean_select_round_trip() -> None:
    """Preserve scalar results through native local variables."""
    program = _single_qubit_program(
        [
            '%classical = cbit.alloc(#cbit.init<zero>) {mqt.register_name = "c"} : !cbit.reg<1>',
            "%zero = arith.constant 0 : index",
            "%condition = cbit.load %classical[%zero] : !cbit.reg<1>",
            "%selected = scf.if %condition -> (i1) {",
            "  %then = cbit.load %classical[%zero] : !cbit.reg<1>",
            "  scf.yield %then : i1",
            "} else {",
            "  %else = cbit.load %classical[%zero] : !cbit.reg<1>",
            "  %true = arith.constant true",
            "  %negated = arith.xori %else, %true : i1",
            "  scf.yield %negated : i1",
            "}",
            "scf.if %selected {",
            "  qc.x %q : !qc.qubit",
            "}",
            "%final = qc.measure %q : !qc.qubit -> i1",
            "cbit.store %final, %classical[%zero] : !cbit.reg<1>",
        ],
        returns_classical=True,
    )

    restored = program.to_qiskit()
    assert sample(restored, shots=1, seed=1) == {"1": 1}


def test_export_control_flow_depth_is_bounded() -> None:
    """Reject structured control flow deeper than 64 levels during export."""
    operations = [
        "%classical = cbit.alloc(#cbit.init<zero>) : !cbit.reg<1>",
        "%zero = arith.constant 0 : index",
    ]
    for depth in range(65):
        operations.extend([
            f"%condition{depth} = cbit.load %classical[%zero] : !cbit.reg<1>",
            f"scf.if %condition{depth} {{",
            "qc.x %q : !qc.qubit",
        ])
    operations.extend(f"{'  ' * depth}}}" for depth in reversed(range(65)))
    program = _single_qubit_program(operations)

    with pytest.raises(RuntimeError, match="control flow exceeds the nesting limit of 64"):
        program.to_qiskit()


def test_unused_nonboolean_result_bearing_if_is_omitted() -> None:
    """Dead classical computations do not restrict circuit export."""
    program = _single_qubit_program([
        "%condition = arith.constant true",
        "%result = scf.if %condition -> (i64) {",
        "  %one = arith.constant 1 : i64",
        "  scf.yield %one : i64",
        "} else {",
        "  %zero = arith.constant 0 : i64",
        "  scf.yield %zero : i64",
        "}",
        "qc.x %q : !qc.qubit",
    ])
    assert program.to_qiskit().count_ops() == {"x": 1}


@pytest.mark.parametrize(
    "write_operations",
    [
        (
            "%measured = qc.measure %q : !qc.qubit -> i1",
            "cbit.store %measured, %classical[%zero] : !cbit.reg<1>",
        ),
        (
            "%always = arith.constant true",
            "scf.if %always {",
            "  %measured = qc.measure %q : !qc.qubit -> i1",
            "  cbit.store %measured, %classical[%zero] : !cbit.reg<1>",
            "}",
        ),
    ],
    ids=["flat-write", "nested-write"],
)
@pytest.mark.parametrize("control", ["if", "switch"])
def test_classical_snapshot_survives_later_writes(write_operations: tuple[str, ...], control: str) -> None:
    """Conditions and switch selectors use the snapshot preceding a write."""
    conditional = (
        "scf.if %stale { qc.x %q : !qc.qubit }"
        if control == "if"
        else """%selector = arith.index_castui %stale : i1 to index
        scf.index_switch %selector
        case 1 { qc.x %q : !qc.qubit scf.yield }
        default { scf.yield }"""
    )
    program = _single_qubit_program(
        [
            '%classical = cbit.alloc(#cbit.init<zero>) {mqt.register_name = "c"} : !cbit.reg<1>',
            "%zero = arith.constant 0 : index",
            "qc.x %q : !qc.qubit",
            "%stale = cbit.load %classical[%zero] : !cbit.reg<1>",
            *write_operations,
            conditional,
            "%final = qc.measure %q : !qc.qubit -> i1",
            "cbit.store %final, %classical[%zero] : !cbit.reg<1>",
        ],
        returns_classical=True,
    )
    restored = program.to_qiskit()
    assert sample(restored, shots=1, seed=1) == {"1": 1}


@pytest.mark.parametrize(
    "overwrite",
    [
        "cbit.store %false, %classical[%zero] : !cbit.reg<1>",
        "cbit.write %false, %classical : i1, !cbit.reg<1>",
        """qc.x %q : !qc.qubit
        %next = qc.measure %q : !qc.qubit -> i1
        cbit.store %next, %classical[%zero] : !cbit.reg<1>""",
        """scf.if %measured {
          cbit.store %false, %classical[%zero] : !cbit.reg<1>
        }""",
    ],
    ids=["bit-store", "register-write", "measurement", "nested-store"],
)
def test_measurement_snapshot_survives_overwritten_destination(overwrite: str) -> None:
    """A measurement SSA value retains its value when its destination changes."""
    program = _single_qubit_program(
        [
            '%classical = cbit.alloc(#cbit.init<zero>) {mqt.register_name = "c"} : !cbit.reg<1>',
            "%zero = arith.constant 0 : index",
            "%false = arith.constant false",
            "qc.x %q : !qc.qubit",
            "%measured = qc.measure %q : !qc.qubit -> i1",
            "cbit.store %measured, %classical[%zero] : !cbit.reg<1>",
            overwrite,
            "scf.if %measured { qc.x %q : !qc.qubit }",
            "%final = qc.measure %q : !qc.qubit -> i1",
            "cbit.store %final, %classical[%zero] : !cbit.reg<1>",
        ],
        returns_classical=True,
    )
    restored = program.to_qiskit()
    expected = "1" if "%next" in overwrite else "0"
    assert sample(restored, shots=1, seed=1) == {expected: 1}


@pytest.mark.parametrize("compiled", [False, True], ids=["round-trip", "compiled"])
def test_qiskit_barrier_labels(*, compiled: bool) -> None:
    """Keep interior, consecutive, and trailing barrier labels on their wires."""
    label = "phase \N{GREEK SMALL LETTER ALPHA}"
    circuit = QuantumCircuit(2)
    circuit.h(0)
    circuit.barrier(0, label=label)
    circuit.barrier(0, label="")
    circuit.cx(0, 1)
    circuit.barrier(0)
    circuit.barrier(1, label="output")

    result = compile_program(circuit) if compiled else QCProgram.from_qiskit(circuit).to_qiskit()
    assert [
        (item.operation.label, [result.find_bit(qubit).index for qubit in item.qubits])
        for item in result.data
        if item.operation.name == "barrier"
    ] == [(label, [0]), ("", [0]), (None, [0]), ("output", [1])]


@pytest.mark.parametrize(
    ("gate", "via_qco"), [("x", False), ("swap", False), ("reset", True), ("barrier", False), ("inv", True)]
)
def test_delayed_measurement_store_across_quantum_operations(gate: str, *, via_qco: bool) -> None:
    """Keep measurements before quantum operations without extra classical bits."""
    instruction = f"qc.{gate} %q0 : !qc.qubit"
    if gate in {"swap", "barrier"}:
        instruction = f"qc.{gate} %q0, %q1 : !qc.qubit, !qc.qubit"
    elif gate == "inv":
        instruction = """qc.inv (%target = %q0) {
      qc.x %target : !qc.qubit
      qc.yield
    } : !qc.qubit"""
    program = QCProgram.from_mlir_str(
        f"""module {{
  func.func @main() -> !cbit.reg<1> attributes {{mqt.entry_point}} {{
    %q0 = qc.alloc : !qc.qubit
    %q1 = qc.alloc : !qc.qubit
    %classical = cbit.alloc(#cbit.init<zero>) {{mqt.register_name = "c"}} : !cbit.reg<1>
    %zero = arith.constant 0 : index
    qc.x %q0 : !qc.qubit
    %measured = qc.measure %q0 : !qc.qubit -> i1
    {instruction}
    cbit.store %measured, %classical[%zero] : !cbit.reg<1>
    qc.dealloc %q0 : !qc.qubit
    qc.dealloc %q1 : !qc.qubit
    return %classical : !cbit.reg<1>
  }}
}}
"""
    )
    if via_qco:
        program = program.to_qco()

    restored = program.to_qiskit()

    assert restored.num_qubits == 2
    assert restored.num_clbits == 1
    assert [
        (
            item.operation.name,
            [restored.find_bit(qubit).index for qubit in item.qubits],
            [restored.find_bit(bit).index for bit in item.clbits],
        )
        for item in restored.data
    ] == [
        ("x", [0], []),
        ("measure", [0], [0]),
        ("x" if gate == "inv" else gate, [0, 1] if gate in {"swap", "barrier"} else [0], []),
    ]
    assert sample(restored, shots=1, seed=1) == {"1": 1}


@pytest.mark.parametrize(
    ("intervening", "expected"),
    [
        pytest.param(
            "scf.if %first { qc.x %q1 : !qc.qubit }\n    cbit.store %first, %c[%zero] : !cbit.reg<2>",
            "11",
            id="measurement-result-control",
        ),
        pytest.param(
            "%old = cbit.load %c[%one] : !cbit.reg<2>\n"
            "    cbit.store %first, %c[%zero] : !cbit.reg<2>\n"
            "    scf.if %old { qc.x %q1 : !qc.qubit }",
            "01",
            id="disjoint-bit-snapshot",
        ),
        pytest.param(
            "%late = arith.constant 0 : index\n    cbit.store %first, %c[%late] : !cbit.reg<2>",
            "01",
            id="late-destination-index",
        ),
    ],
)
def test_delayed_measurement_store_preserves_scalar_uses(intervening: str, expected: str) -> None:
    """Preserve measured and loaded bits without redundant scalar snapshots."""
    program = QCProgram.from_mlir_str(
        f"""module {{
  func.func @main() -> !cbit.reg<2> attributes {{mqt.entry_point}} {{
    %q0 = qc.alloc : !qc.qubit
    %q1 = qc.alloc : !qc.qubit
    %c = cbit.alloc(#cbit.init<zero>) : !cbit.reg<2>
    %zero = arith.constant 0 : index
    %one = arith.constant 1 : index
    qc.x %q0 : !qc.qubit
    %first = qc.measure %q0 : !qc.qubit -> i1
    {intervening}
    %second = qc.measure %q1 : !qc.qubit -> i1
    cbit.store %second, %c[%one] : !cbit.reg<2>
    qc.dealloc %q0 : !qc.qubit
    qc.dealloc %q1 : !qc.qubit
    return %c : !cbit.reg<2>
  }}
}}
"""
    )
    original = str(program)

    restored = program.to_qiskit(copy=True)

    assert str(program) == original
    assert restored.num_clbits == 2
    assert restored.num_vars == 0
    assert sample(program, shots=1, seed=1) == {expected: 1}
    assert sample(restored, shots=1, seed=1) == {expected: 1}


@pytest.mark.parametrize("case", ["same-register", "distinct-registers", "reverse-stores", "repeated-qubit"])
def test_delayed_measurement_store_across_measurements(case: str) -> None:
    """Preserve each grouped measurement's destination and quantum ordering."""
    result_type = "!cbit.reg<2>"
    registers = '%c = cbit.alloc(#cbit.init<zero>) {mqt.register_name = "c"} : !cbit.reg<2>'
    destinations = ["%c[%zero] : !cbit.reg<2>", "%c[%one] : !cbit.reg<2>"]
    return_value = "%c : !cbit.reg<2>"
    if case == "distinct-registers":
        result_type = "(!cbit.reg<1>, !cbit.reg<1>)"
        registers = """%c = cbit.alloc(#cbit.init<zero>) {mqt.register_name = "c"} : !cbit.reg<1>
    %d = cbit.alloc(#cbit.init<zero>) {mqt.register_name = "d"} : !cbit.reg<1>"""
        destinations = ["%c[%zero] : !cbit.reg<1>", "%d[%zero] : !cbit.reg<1>"]
        return_value = "%c, %d : !cbit.reg<1>, !cbit.reg<1>"
    stores = [
        f"cbit.store %{value}, {destination}"
        for value, destination in zip(("first", "second"), destinations, strict=True)
    ]
    if case == "reverse-stores":
        stores.reverse()
    store_operations = "\n    ".join(stores)
    second_qubit = 0 if case == "repeated-qubit" else 1
    between = "qc.x %q0 : !qc.qubit" if case == "repeated-qubit" else ""
    program = QCProgram.from_mlir_str(
        f"""module {{
  func.func @main() -> {result_type} attributes {{mqt.entry_point}} {{
    %q0 = qc.alloc : !qc.qubit
    %q1 = qc.alloc : !qc.qubit
    {registers}
    %zero = arith.constant 0 : index
    %one = arith.constant 1 : index
    qc.x %q0 : !qc.qubit
    %first = qc.measure %q0 : !qc.qubit -> i1
    {between}
    %second = qc.measure %q{second_qubit} : !qc.qubit -> i1
    {store_operations}
    qc.dealloc %q0 : !qc.qubit
    qc.dealloc %q1 : !qc.qubit
    return {return_value}
  }}
}}
"""
    )

    restored = program.to_qiskit()

    assert restored.num_clbits == 2
    assert [
        (restored.find_bit(item.qubits[0]).index, restored.find_bit(item.clbits[0]).index)
        for item in restored.data
        if item.operation.name == "measure"
    ] == [(0, 0), (second_qubit, 1)]
    assert sample(restored, shots=1, seed=1) == {"01": 1}


@pytest.mark.parametrize("control", ["quantum", "classical"])
@pytest.mark.parametrize("enabled", [False, True], ids=["false", "true"])
def test_delayed_measurement_store_across_independent_control(control: str, *, enabled: bool) -> None:
    """Cross control regions without changing their condition or adding clbits."""
    result_type = "!cbit.reg<2>"
    return_value = "%c : !cbit.reg<2>"
    initialization = "qc.x %control : !qc.qubit" if enabled else ""
    instruction = """qc.ctrl(%control) targets (%target = %q1) {
      qc.x %target : !qc.qubit
      qc.yield
    } : {!qc.qubit}, {!qc.qubit}"""
    if control == "classical":
        result_type = "(!cbit.reg<2>, !cbit.reg<1>)"
        return_value = "%c, %other : !cbit.reg<2>, !cbit.reg<1>"
        initialization += """
    %other = cbit.alloc(#cbit.init<zero>) {mqt.register_name = "other"} : !cbit.reg<1>
    %condition_bit = qc.measure %control : !qc.qubit -> i1
    cbit.store %condition_bit, %other[%zero] : !cbit.reg<1>"""
        instruction = """%condition = cbit.load %other[%zero] : !cbit.reg<1>
    scf.if %condition {
      qc.x %q1 : !qc.qubit
    }"""
    program = QCProgram.from_mlir_str(
        f"""module {{
  func.func @main() -> {result_type} attributes {{mqt.entry_point}} {{
    %q0 = qc.alloc : !qc.qubit
    %q1 = qc.alloc : !qc.qubit
    %control = qc.alloc : !qc.qubit
    %c = cbit.alloc(#cbit.init<zero>) {{mqt.register_name = "c"}} : !cbit.reg<2>
    %zero = arith.constant 0 : index
    %one = arith.constant 1 : index
    {initialization}
    qc.x %q0 : !qc.qubit
    %first = qc.measure %q0 : !qc.qubit -> i1
    {instruction}
    cbit.store %first, %c[%zero] : !cbit.reg<2>
    %second = qc.measure %q1 : !qc.qubit -> i1
    cbit.store %second, %c[%one] : !cbit.reg<2>
    qc.dealloc %q0 : !qc.qubit
    qc.dealloc %q1 : !qc.qubit
    qc.dealloc %control : !qc.qubit
    return {return_value}
  }}
}}
"""
    )

    restored = program.to_qiskit()

    assert restored.num_clbits == (3 if control == "classical" else 2)
    expected = f"{int(enabled)}1"
    if control == "classical":
        expected = f"{int(enabled)}{expected}"
    assert sample(restored, shots=1, seed=1) == {expected: 1}


@pytest.mark.parametrize(
    ("access", "expected"),
    [
        ("%bit = cbit.load %c[%one] : !cbit.reg<2>\n    scf.if %bit { qc.x %q : !qc.qubit }", "01"),
        ("cbit.store %true, %c[%one] : !cbit.reg<2>", "11"),
    ],
    ids=["load", "store"],
)
def test_delayed_measurement_store_across_disjoint_bit(access: str, expected: str) -> None:
    """Cross accesses to another static bit in the destination register."""
    program = QCProgram.from_mlir_str(
        f"""module {{
  func.func @main() -> !cbit.reg<2> attributes {{mqt.entry_point}} {{
    %q = qc.alloc : !qc.qubit
    %c = cbit.alloc(#cbit.init<zero>) : !cbit.reg<2>
    %zero = arith.constant 0 : index
    %one = arith.constant 1 : index
    %true = arith.constant true
    qc.x %q : !qc.qubit
    %measured = qc.measure %q : !qc.qubit -> i1
    {access}
    cbit.store %measured, %c[%zero] : !cbit.reg<2>
    qc.dealloc %q : !qc.qubit
    return %c : !cbit.reg<2>
  }}
}}
"""
    )
    restored = program.to_qiskit()
    assert restored.num_clbits == 2
    assert sample(restored, shots=1, seed=1) == {expected: 1}


@pytest.mark.parametrize("allocate_destination", [False, True], ids=["other-register", "destination"])
def test_delayed_measurement_store_across_allocation(*, allocate_destination: bool) -> None:
    """Fuse across another allocation, but never across the destination's allocation."""
    allocation = "%classical = cbit.alloc(#cbit.init<zero>) : !cbit.reg<1>"
    program = _single_qubit_program(
        [
            *([] if allocate_destination else [allocation]),
            "%zero = arith.constant 0 : index",
            "qc.x %q : !qc.qubit",
            "%measured = qc.measure %q : !qc.qubit -> i1",
            allocation if allocate_destination else "%other = cbit.alloc(#cbit.init<zero>) : !cbit.reg<1>",
            "cbit.store %measured, %classical[%zero] : !cbit.reg<1>",
        ],
        returns_classical=True,
    )
    restored = program.to_qiskit()
    assert restored.num_clbits == (2 if allocate_destination else 1)
    assert sample(restored, shots=1, seed=1) == {"11" if allocate_destination else "1": 1}


@pytest.mark.parametrize(
    ("store_order", "via_qco"),
    [((0, 1, 2), False), ((2, 1, 0), True)],
)
def test_grouped_measurements_keep_order_for_each_destination(store_order: tuple[int, ...], *, via_qco: bool) -> None:
    """Reorder disjoint destinations while preserving repeated-bit writes."""
    destinations = [0, 1, 0]
    stores = [f"cbit.store %m{index}, %c[%i{destinations[index]}] : !cbit.reg<2>" for index in store_order]
    program = QCProgram.from_mlir_str(
        """module {
  func.func @main() -> !cbit.reg<2> attributes {mqt.entry_point} {
    %q = qc.alloc : !qc.qubit
    %c = cbit.alloc(#cbit.init<zero>) : !cbit.reg<2>
    qc.x %q : !qc.qubit
    %m0 = qc.measure %q : !qc.qubit -> i1
    qc.x %q : !qc.qubit
    %m1 = qc.measure %q : !qc.qubit -> i1
    %m2 = qc.measure %q : !qc.qubit -> i1
    %i0 = arith.constant 0 : index
    %i1 = arith.constant 1 : index
    """
        + "\n    ".join(stores)
        + """
    qc.dealloc %q : !qc.qubit
    return %c : !cbit.reg<2>
  }
}
"""
    )
    if via_qco:
        program = program.to_qco()
    original_ir = program.ir
    restored = program.to_qiskit(copy=True)
    reversed_writes = store_order.index(2) < store_order.index(0)
    assert restored.num_clbits == (3 if reversed_writes else 2)
    assert sample(program, shots=1, seed=1) == {"01" if reversed_writes else "00": 1}
    assert sample(restored, shots=1, seed=1) == {"011" if reversed_writes else "00": 1}
    assert program.ir == original_ir


@pytest.mark.parametrize(
    "write",
    [
        "cbit.store %false, %classical[%zero] : !cbit.reg<1>",
        "cbit.write %false, %classical : i1, !cbit.reg<1>",
    ],
    ids=["bit-store", "register-write"],
)
def test_delayed_measurement_store_preserves_intervening_access(write: str) -> None:
    """Do not move a measurement's store across accesses to its destination."""
    program = _single_qubit_program(
        [
            '%classical = cbit.alloc(#cbit.init<zero>) {mqt.register_name = "c"} : !cbit.reg<1>',
            "%zero = arith.constant 0 : index",
            "%false = arith.constant false",
            "qc.x %q : !qc.qubit",
            "%measured = qc.measure %q : !qc.qubit -> i1",
            write,
            "cbit.store %measured, %classical[%zero] : !cbit.reg<1>",
        ],
        returns_classical=True,
    )
    restored = program.to_qiskit()
    assert restored.num_clbits == 2
    assert sample(restored, shots=1, seed=1) == {"11": 1}


@pytest.mark.parametrize("consume_before_store", [True, False], ids=["before-store", "after-store"])
def test_delayed_measurement_store_preserves_snapshot(*, consume_before_store: bool) -> None:
    """Capture a bit before its destination is written by a fused measurement."""
    consumer = "scf.if %old { qc.x %controlled_qubit : !qc.qubit }"
    program = QCProgram.from_mlir_str(
        f"""module {{
  func.func @main() -> !cbit.reg<1> attributes {{mqt.entry_point}} {{
    %measured_qubit = qc.alloc : !qc.qubit
    %controlled_qubit = qc.alloc : !qc.qubit
    %classical = cbit.alloc(#cbit.init<zero>) {{mqt.register_name = "c"}} : !cbit.reg<1>
    %zero = arith.constant 0 : index
    %old = cbit.load %classical[%zero] : !cbit.reg<1>
    qc.x %measured_qubit : !qc.qubit
    %measured = qc.measure %measured_qubit : !qc.qubit -> i1
    {consumer if consume_before_store else ""}
    cbit.store %measured, %classical[%zero] : !cbit.reg<1>
    {"" if consume_before_store else consumer}
    %final = qc.measure %controlled_qubit : !qc.qubit -> i1
    cbit.store %final, %classical[%zero] : !cbit.reg<1>
    qc.dealloc %measured_qubit : !qc.qubit
    qc.dealloc %controlled_qubit : !qc.qubit
    return %classical : !cbit.reg<1>
  }}
}}
"""
    )

    assert sample(program, shots=1, seed=1) == {"0": 1}
    restored = program.to_qiskit()
    assert restored.num_clbits == 1
    assert sample(restored, shots=1, seed=1) == {"0": 1}


def test_multi_result_boolean_select_round_trip() -> None:
    """Multiple branch results survive export without additional classical bits."""
    program = _single_qubit_program([
        "%condition = arith.constant true",
        "%first, %second = scf.if %condition -> (i1, i1) {",
        "  %true = arith.constant true",
        "  %false = arith.constant false",
        "  scf.yield %true, %false : i1, i1",
        "} else {",
        "  %true = arith.constant true",
        "  %false = arith.constant false",
        "  scf.yield %false, %true : i1, i1",
        "}",
        "scf.if %first {",
        "  qc.x %q : !qc.qubit",
        "}",
    ])

    circuit = program.to_qiskit()
    assert circuit.num_clbits == 0
    circuit.measure_all()
    assert sample(circuit, shots=1, seed=1) == {"1": 1}


@pytest.mark.parametrize("enabled", [False, True])
def test_conditionally_initialized_cbit_export(*, enabled: bool) -> None:
    """Read a local bit only on the execution paths that initialize it."""
    program = _single_qubit_program(
        [
            "%classical = cbit.alloc(#cbit.init<zero>) : !cbit.reg<1>",
            "%local = cbit.alloc(#cbit.init<undefined>) : !cbit.reg<1>",
            "%zero = arith.constant 0 : index",
            "%true = arith.constant true",
            "qc.x %q : !qc.qubit" if enabled else "",
            "%condition = qc.measure %q : !qc.qubit -> i1",
            "qc.reset %q : !qc.qubit",
            "scf.if %condition { cbit.store %true, %local[%zero] : !cbit.reg<1> }",
            "scf.if %condition {",
            "  %value = cbit.load %local[%zero] : !cbit.reg<1>",
            "  scf.if %value { qc.x %q : !qc.qubit }",
            "}",
            "%result = qc.measure %q : !qc.qubit -> i1",
            "cbit.store %result, %classical[%zero] : !cbit.reg<1>",
        ],
        returns_classical=True,
    )
    assert sample(program, shots=1, seed=1) == {str(int(enabled)): 1}
    assert next(iter(sample(program.to_qiskit(), shots=1, seed=1))).startswith(str(int(enabled)))


@pytest.mark.parametrize(
    ("expression", "error"),
    [
        (
            """%left = arith.index_castui %bit : i1 to index
    %right = arith.constant 1 : index
    %condition = arith.cmpi eq, %left, %right : index""",
            "integer comparisons require integer operands",
        ),
        (
            """%infinity = arith.constant 0x7FF0000000000000 : f64
    %zero = arith.uitofp %bit : i1 to f64
    %condition = arith.cmpf oeq, %infinity, %zero : f64""",
            "floating-point literals must be finite",
        ),
    ],
    ids=["index", "nonfinite"],
)
def test_unsupported_export_expressions_fail_closed(expression: str, error: str) -> None:
    """Reject unsupported expression forms before modifying the source program."""
    program = _single_qubit_program([
        '%classical = cbit.alloc(#cbit.init<zero>) {mqt.register_name = "c"} : !cbit.reg<1>',
        "%index = arith.constant 0 : index",
        "%bit = cbit.load %classical[%index] : !cbit.reg<1>",
        *expression.splitlines(),
        "scf.if %condition {",
        "  qc.x %q : !qc.qubit",
        "}",
    ])
    source = program.ir

    with pytest.raises(RuntimeError, match=error):
        program.to_qiskit(copy=True)

    assert program.ir == source


@pytest.mark.parametrize(
    ("condition", "operation"),
    [
        (expr.logic_and(expr.equal(1, 1), expr.equal(0, 1)), "scf.if"),
        (expr.equal(expr.bit_and(expr.lift(2, types.Uint(8)), 3), 2), "arith.andi"),
        (expr.equal(expr.bit_xor(expr.lift(2, types.Uint(8)), 3), 5), "arith.xori"),
        (expr.less(expr.add(expr.lift(2, types.Uint(8)), 1), 8), "arith.addi"),
        (
            expr.greater(expr.cast(expr.lift(2, types.Uint(8)), types.Float()), 0.5),
            "arith.uitofp",
        ),
        (expr.not_equal(expr.lift(0.5, types.Float()), 0.0), "arith.cmpf une"),
        (expr.less_equal(expr.lift(0.5, types.Float()), 0.5), "arith.cmpf ole"),
        (expr.cast(expr.lift(0.5, types.Float()), types.Bool()), "arith.cmpf une"),
        (expr.greater(expr.negate(expr.lift(0.5, types.Float())), -1.0), "arith.negf"),
    ],
)
def test_bool_uint_and_float_expressions(condition: expr.Expr, operation: str) -> None:
    """Round-trip representative Bool, Uint, and Float expressions."""
    circuit = QuantumCircuit(1, 1)
    with circuit.if_test(condition):
        circuit.x(0)
    circuit.measure(0, 0)
    program = QCProgram.from_qiskit(circuit)
    assert operation in program.ir
    restored = program.to_qiskit()
    expected = "0" if operation in {"scf.if", "arith.xori"} else "1"
    assert sample(restored, shots=1, seed=1) == {expected: 1}


@pytest.mark.parametrize("via_qiskit", [False, True])
@pytest.mark.parametrize("value", [2, 3])
def test_integer_low_bit_folding(value: int, *, via_qiskit: bool) -> None:
    """Indexing and truncation preserve the low bit rather than truthiness."""
    if via_qiskit:
        condition = expr.index(expr.lift(value, types.Uint(3)), expr.lift(0, types.Uint(3)))
        circuit = QuantumCircuit(1)
        with circuit.if_test(condition):
            circuit.x(0)
        program = QCProgram.from_qiskit(circuit)
    else:
        program = _single_qubit_program([
            f"%value = arith.constant {value} : i3",
            "%condition = arith.trunci %value : i3 to i1",
            "scf.if %condition {",
            "  qc.x %q : !qc.qubit",
            "}",
        ])
    assert "arith.trunci" in program.ir
    restored = program.to_qiskit()
    assert restored.count_ops() == ({"x": 1} if value & 1 else {})


def _cbit_load_indices(ir: str) -> list[int]:
    """Extract the constant indices used by CBit loads.

    Args:
        ir: MLIR text to inspect.

    Returns:
        The CBit load indices in occurrence order.
    """
    constants = {
        name: int(value) for name, value in re.findall(r"(?m)^\s*(%[-\w.$]+) = arith\.constant (\d+) : index$", ir)
    }
    return [constants[name] for name in re.findall(r"(?m)^\s*%[-\w.$]+ = cbit\.load [^\[]+\[(%[-\w.$]+)\]", ir)]


def test_uint_register_cast_to_bool_tests_all_bits() -> None:
    """Treat a Uint register as true when any bit is set."""
    circuit = QuantumCircuit(1, 2)
    circuit.x(0)
    circuit.measure(0, 1)
    with circuit.if_test(expr.cast(circuit.cregs[0], types.Bool())):
        circuit.z(0)

    program = QCProgram.from_qiskit(circuit)
    ir = program.ir

    assert "arith.cmpi ne" in ir
    assert "arith.trunci" not in ir

    restored = program.to_qiskit()
    round_trip_ir = QCProgram.from_qiskit(restored).ir
    assert "arith.cmpi ne" in round_trip_ir
    assert "arith.trunci" not in round_trip_ir


def test_public_expression_condition_mutation_is_observed() -> None:
    """Import the current public expression after condition mutation."""
    circuit = QuantumCircuit(1, 2)
    with circuit.if_test(expr.logic_and(circuit.clbits[0], circuit.clbits[1])):
        circuit.x(0)
    operation = circuit.data[0].operation
    assert isinstance(operation, IfElseOp)
    operation.condition = expr.logic_or(circuit.clbits[0], circuit.clbits[1])

    program = QCProgram.from_qiskit(circuit)
    assert "scf.if" in program.ir
    restored = program.to_qiskit()
    condition = restored.data[0].operation.condition

    assert isinstance(condition, expr.Expr)
    assert expr.structurally_equivalent(condition, expr.logic_or(*restored.clbits))


def test_public_tuple_condition_mutation_is_observed() -> None:
    """Import the current bit and value after tuple-condition mutation."""
    body = QuantumCircuit(1)
    body.x(0)
    circuit = QuantumCircuit(1, 2)
    circuit.if_test((circuit.clbits[0], False), body, circuit.qubits, [])
    operation = circuit.data[0].operation
    assert isinstance(operation, IfElseOp)
    operation.condition = (circuit.clbits[1], True)

    ir = QCProgram.from_qiskit(circuit).ir

    assert _cbit_load_indices(ir) == [1]
    assert "arith.constant true" in ir
    assert "arith.constant false" not in ir


def test_narrow_uint_switch_literal_is_rejected() -> None:
    """Reject a Uint literal that does not fit its declared width."""
    circuit = QuantumCircuit(1, 1)
    with circuit.switch(expr.Value(3, types.Uint(1)), None, None, None, label=None) as case, case(0):
        circuit.x(0)

    with pytest.raises(RuntimeError, match=r"Uint literal.*does not fit"):
        QCProgram.from_qiskit(circuit)


@pytest.mark.parametrize(
    "invalid",
    [
        expr.Binary(expr.Binary.Op.ADD, expr.Value(1, types.Uint(1)), expr.Value(1, types.Uint(1)), types.Bool()),
        expr.Cast(
            expr.Unary(expr.Unary.Op.NEGATE, expr.Value(1, types.Uint(2)), types.Uint(2)),
            types.Bool(),
            implicit=False,
        ),
    ],
    ids=["boolean-sum", "unsigned-negation"],
)
def test_malformed_public_expression_type_is_rejected(invalid: expr.Expr) -> None:
    """Reject inconsistent operator types even inside a Boolean condition."""
    circuit = QuantumCircuit(1)
    with circuit.if_test(expr.equal(1, 1)):
        circuit.x(0)
    operation = circuit.data[0].operation
    assert isinstance(operation, IfElseOp)
    operation.condition = invalid

    with pytest.raises(RuntimeError, match="incompatible operator and operand types"):
        QCProgram.from_qiskit(circuit)


def test_classical_captures_execute_after_round_trip() -> None:
    """Execute reordered bit captures through nested if, while, and switch blocks."""
    circuit = QuantumCircuit(3, 3)
    always, never = True, False
    with circuit.if_test(expr.logic_and(expr.lift(always), expr.logic_not(expr.lift(never)))):
        circuit.x(0)
    circuit.measure(0, 2)
    with circuit.if_test(expr.logic_and(circuit.clbits[2], expr.logic_not(circuit.clbits[0]))):
        with circuit.while_loop(expr.equal(circuit.cregs[0], 4)):
            circuit.x(1)
            circuit.measure(1, 0)
        with circuit.switch(expr.bit_xor(circuit.cregs[0], 1)) as case, case(4):
            circuit.x(2)
    circuit.measure(2, 1)
    restored = QCProgram.from_qiskit(circuit).to_qiskit()
    assert sample(restored, shots=1, seed=1) == {"111": 1}


def test_classical_expression_register_captures_round_trip_on_import() -> None:
    """Preserve a captured register and an in-range runtime shift."""
    circuit = QuantumCircuit(4, 3)
    circuit.x([0, 1])
    circuit.measure(range(3), range(3))
    distance = expr.bit_and(circuit.cregs[0], 1)
    condition = expr.equal(expr.shift_left(expr.bit_xor(circuit.cregs[0], 1), distance), 4)
    with circuit.if_test(condition):
        circuit.x(3)

    circuit.measure(3, 2)
    restored = QCProgram.from_qiskit(circuit).to_qiskit()
    assert sample(restored, shots=1, seed=1) == {"111": 1}


def test_width_one_register_bitwise_expression_round_trips() -> None:
    """Keep one-bit register expressions typed as Qiskit Uint values."""
    circuit = QuantumCircuit(2, 1)
    circuit.measure(0, 0)
    condition = expr.equal(expr.bit_xor(circuit.cregs[0], 1), 0)
    with circuit.if_test(condition):
        circuit.x(1)
    circuit.measure(1, 0)
    restored = QCProgram.from_qiskit(circuit).to_qiskit()
    assert sample(restored, shots=1, seed=1) == {"0": 1}


def test_condition_only_captures_execute_with_reordered_parent_bits() -> None:
    """Resolve nested conditions whose bodies have no classical operands."""
    flip = QuantumCircuit(1)
    flip.x(0)
    middle = QuantumCircuit(2, 2)
    middle.if_test(expr.logic_not(middle.clbits[0]), flip, [middle.qubits[0]], [])
    middle.switch(
        expr.bit_xor(middle.cregs[0], 1),
        [(3, flip), (CASE_DEFAULT, QuantumCircuit(1))],
        [middle.qubits[1]],
        [],
    )
    circuit = QuantumCircuit(2, 2)
    circuit.x(0)
    circuit.measure(0, 0)
    circuit.reset(0)
    circuit.if_test((circuit.clbits[0], True), middle, circuit.qubits, list(reversed(circuit.clbits)))
    circuit.measure(range(2), range(2))
    restored = QCProgram.from_qiskit(circuit).to_qiskit()
    assert sample(restored, shots=1, seed=1) == {"11": 1}


def test_nested_tuple_clbit_condition_executes_after_round_trip() -> None:
    """Resolve a tuple condition inside a loop through the root Clbit map."""
    circuit = QuantumCircuit(2, 2)
    circuit.x(1)
    circuit.measure(1, 1)
    with circuit.for_loop(range(3)), circuit.if_test((circuit.clbits[1], True)):
        circuit.x(0)
    circuit.measure(0, 0)
    restored = QCProgram.from_qiskit(circuit).to_qiskit()
    assert sample(restored, shots=1, seed=1) == {"11": 1}


def test_classical_expression_rejects_mismatched_instruction_captures() -> None:
    """Reject an instruction capture list that does not match its block."""
    circuit = QuantumCircuit(1, 1)
    with circuit.if_test(expr.logic_not(circuit.clbits[0])):
        circuit.x(0)
    instruction = circuit.data[0]
    circuit._data[0] = instruction.replace(clbits=())  # ruff: ignore[private-member-access]

    with pytest.raises(RuntimeError, match="incompatible classical-bit captures"):
        QCProgram.from_qiskit(circuit)


def test_control_flow_rejects_mismatched_qubit_captures() -> None:
    """Reject a qubit capture list that does not match its block."""
    circuit = QuantumCircuit(2, 1)
    with circuit.if_test((circuit.clbits[0], True)):
        circuit.cx(0, 1)
    instruction = circuit.data[0]
    circuit._data[0] = instruction.replace(qubits=(circuit.qubits[0],))  # ruff: ignore[private-member-access]

    with pytest.raises(RuntimeError, match="incompatible qubit captures"):
        QCProgram.from_qiskit(circuit)


def test_excessively_nested_classical_expression_is_rejected() -> None:
    """Bound native normalization before recursive expression traversal."""
    condition: expr.Expr = expr.equal(1, 1)
    for _ in range(64):
        condition = expr.logic_not(condition)
    circuit = QuantumCircuit(1)
    with circuit.if_test(condition):
        circuit.x(0)

    with pytest.raises(RuntimeError, match="expressions exceed the nesting limit of 64"):
        QCProgram.from_qiskit(circuit)


def test_oversized_classical_expression_is_rejected() -> None:
    """Bound the total size of a balanced classical expression."""
    level = [expr.equal(1, 1) for _ in range(4097)]
    while len(level) > 1:
        level = [
            expr.logic_or(level[index], level[index + 1]) if index + 1 < len(level) else level[index]
            for index in range(0, len(level), 2)
        ]
    circuit = QuantumCircuit(1)
    with circuit.if_test(level[0]):
        circuit.x(0)
    source_data = list(circuit.data)

    with pytest.raises(RuntimeError, match="expressions exceed the node limit of 16384"):
        QCProgram.from_qiskit(circuit)

    assert list(circuit.data) == source_data


def test_excessively_nested_control_flow_is_rejected() -> None:
    """Bound control-flow traversal independently of definition depth."""
    body = QuantumCircuit(1, 1)
    body.x(0)
    for _ in range(65):
        outer = QuantumCircuit(1, 1)
        outer.if_test((outer.clbits[0], False), body, outer.qubits, outer.clbits)
        body = outer

    with pytest.raises(RuntimeError, match="control flow exceeds the nesting limit of 64"):
        QCProgram.from_qiskit(body)


@pytest.mark.parametrize("dialect", ["qc", "qco"])
def test_qpy_round_trip(dialect: str) -> None:
    """Exchange one circuit through QPY while preserving parameter identities and phase."""
    angles = ParameterVector("angles", 2)
    circuit = QuantumCircuit(2, global_phase=0.25)
    circuit.h(0)
    circuit.cx(0, 1)
    circuit.rz(angles[0] + 2 * angles[1], 1)
    source = BytesIO()
    qpy.dump(circuit, source, version=17)
    source.seek(0)
    (loaded,) = qpy.load(source)
    program = QCProgram.from_qiskit(loaded)
    if dialect == "qco":
        program = program.to_qco()
    original_ir = program.ir

    output = BytesIO()
    qpy.dump(program.to_qiskit(copy=True), output, version=17)
    assert program.ir == original_ir
    output.seek(0)
    (restored,) = qpy.load(output)
    bindings = {angles[0]: 0.125, angles[1]: -0.75}
    np.testing.assert_allclose(
        Operator(restored.assign_parameters(bindings)).data,
        Operator(circuit.assign_parameters(bindings)).data,
        atol=1e-12,
    )


@pytest.mark.parametrize("identity", [0, (1 << 128) - 1])
@pytest.mark.parametrize("pipeline", ["qc", "qco", "optimized"])
def test_original_parameter_binds_after_compiler_round_trip(identity: int, pipeline: str) -> None:
    """Keep the original externally bindable identity through native IR."""
    theta = Parameter("theta", uuid=UUID(int=identity))
    circuit = QuantumCircuit(1, global_phase=theta / 4)
    circuit.ry(2 * theta, 0)
    circuit.rz(theta, 0)
    qc = QCProgram.from_qiskit(circuit)
    assert 'mqt.input_name = "theta"' in qc.ir
    program = QCProgram.from_mlir_str(qc.ir)
    if pipeline != "qc":
        qco = program.to_qco()
        if pipeline == "optimized":
            qco.run_pass_pipeline("mqt-qco-default")
        program = qco.to_qc()
    restored = program.to_qiskit(copy=True)

    assert restored.parameters == {theta}
    assert np.allclose(
        Operator(restored.assign_parameters({theta: 0.3})).data,
        Operator(circuit.assign_parameters({theta: 0.3})).data,
    )
    assert program.to_qiskit().parameters == {theta}


def test_merged_symbolic_rotations_round_trip() -> None:
    """Keep the original parameter bindable after merging adjacent rotations."""
    theta = Parameter("theta")
    circuit = QuantumCircuit(5)
    for wire, rotate in enumerate((circuit.rx, circuit.ry, circuit.rz)):
        rotate(theta, wire)
        rotate(0.2, wire)
    circuit.p(theta, 3)
    circuit.ry(0.4, 3)
    circuit.p(-theta, 3)
    circuit.rx(theta, 4)
    circuit.rx(-theta, 4)
    circuit.p(theta, 4)
    program = QCProgram.from_qiskit(circuit).to_qco()
    program.run_pass_pipeline("merge-single-qubit-rotation-gates")
    restored = program.to_qiskit()

    assert len(restored.data) == circuit.num_qubits
    assert restored.parameters == {theta}
    values = {theta: 2 * np.pi + 0.37}
    np.testing.assert_allclose(
        Operator(restored.assign_parameters(values)).data,
        Operator(circuit.assign_parameters(values)).data,
        atol=1e-12,
        rtol=0,
    )


def test_merged_u_preserves_large_outer_phases() -> None:
    """Keep offsets and avoid overflow when Qiskit adds the two outer U angles."""
    theta, phi = ParameterVector("angles", 2)
    circuit = QuantumCircuit(2)
    circuit.h(0)
    circuit.p(phi, 0)
    circuit.p(theta, 1)
    circuit.ry(0.4, 1)
    circuit.p(theta, 1)
    program = QCProgram.from_qiskit(circuit).to_qco()
    program.run_pass_pipeline("merge-single-qubit-rotation-gates")
    restored = program.to_qiskit(copy=True)

    assert restored.size() == 2
    for offset, phase in ((0.37, -0.4), (1e16, 1e308), (1e308, 1e16)):
        values = {phi: offset, theta: phase}
        expected = Operator(circuit.assign_parameters(values)).data
        np.testing.assert_allclose(Operator(restored.assign_parameters(values)).data, expected, atol=1e-12, rtol=0)
        partial = program.bind_parameters({phi.name: offset}, copy=True).to_qiskit()
        assert partial.parameters == {theta}
        np.testing.assert_allclose(
            Operator(partial.assign_parameters({theta: phase})).data, expected, atol=1e-12, rtol=0
        )


def test_native_u_fusion_preserves_large_phase_offset() -> None:
    """Preserve the other U angle when folding a native phase gate."""
    theta = Parameter("theta")
    circuit = QuantumCircuit(1)
    circuit.u(0, 0, theta, 0)
    circuit.u(0.4, 0.2, 0, 0)
    target = Target.from_configuration(basis_gates=["u"], num_qubits=1)
    restored = compile_program(circuit, target=target, output=OutputFormat.QISKIT)
    assert restored.size() == 1
    np.testing.assert_allclose(
        Operator(restored.assign_parameters({theta: 1e16})).data,
        Operator(circuit.assign_parameters({theta: 1e16})).data,
        atol=1e-12,
        rtol=0,
    )


def test_long_rotation_sums_bind_after_qpy_round_trip() -> None:
    """Keep repeated terms compact and limit substitutions involving independent angles."""
    angles = ParameterVector("angles", 16)
    circuit = QuantumCircuit(2)
    for _ in range(4096):
        circuit.rx(angles[0], 0)
        circuit.rx(angles[1], 0)
    for angle in angles:
        circuit.ry(angle, 1)
    program = QCProgram.from_qiskit(circuit).to_qco()
    program.run_pass_pipeline("merge-single-qubit-rotation-gates")
    data = BytesIO()
    qpy.dump(program.to_qiskit(), data, version=17)
    data.seek(0)
    (restored,) = qpy.load(data)

    assert restored.count_ops()["rx"] == 1
    assert 1 < restored.count_ops()["ry"] < len(angles)
    values = {angle: 0.125 * i for i, angle in enumerate(angles)}
    values[angles[0]] = 1e16
    np.testing.assert_allclose(
        Operator(restored.assign_parameters(values)).data,
        Operator(circuit.assign_parameters(values)).data,
        atol=1e-10,
        rtol=0,
    )


def test_rotation_merge_keeps_deep_expressions_exportable() -> None:
    """Leave room for the original expression near Qiskit export's depth limit."""
    theta = Parameter("theta")
    angle: ParameterExpression = theta
    for _ in range(31):
        angle = angle.sin().cos()
    circuit = QuantumCircuit(2)
    circuit.rz(angle, 0)
    circuit.cx(0, 1)
    values = {theta: 0.37}
    program = QCProgram.from_qiskit(circuit).to_qco()
    program.run_pass_pipeline("fuse-single-qubit-unitary-runs{basis=u}")
    synthesized = program.to_qiskit()
    assert synthesized.size() == 2
    np.testing.assert_allclose(
        Operator(synthesized.assign_parameters(values)).data,
        Operator(circuit.assign_parameters(values)).data,
        atol=1e-12,
        rtol=0,
    )

    circuit.rz(angle, 0)
    circuit.rx(angle, 1)
    circuit.rx(0.2, 1)
    restored = compile_program(circuit)
    np.testing.assert_allclose(
        Operator(restored.assign_parameters(values)).data,
        Operator(circuit.assign_parameters(values)).data,
        atol=1e-12,
        rtol=0,
    )

    phases = QuantumCircuit(2)
    phases.h(0)
    phases.p(2 * angle, 0)
    phases.u(0, 0, 2 * angle, 1)
    phases.u(0.4, 0.2, 0, 1)
    target = Target.from_configuration(basis_gates=["u", "cx"], num_qubits=2)
    restored = compile_program(phases, target=target, output=OutputFormat.QISKIT)
    np.testing.assert_allclose(
        Operator(restored.assign_parameters(values)).data,
        Operator(phases.assign_parameters(values)).data,
        atol=1e-12,
        rtol=0,
    )


@pytest.mark.parametrize(
    "pipeline",
    [
        "merge-single-qubit-rotation-gates",
        "mqt-qco-default",
        "fuse-single-qubit-unitary-runs",
        "fuse-single-qubit-unitary-runs{basis=xzx}",
    ],
)
def test_mixed_symbolic_rotations_round_trip(pipeline: str) -> None:
    """Keep mixed-axis runs bindable, including at singular Euler angles."""
    theta, phi = ParameterVector("angles", 2)
    circuit = QuantumCircuit(2)
    circuit.rx(theta, 0)
    circuit.ry(1e16, 0)
    circuit.u(phi.sin(), theta / 2, 0.3, 1)
    circuit.h(1)
    circuit.rx(theta + phi, 1)
    program = QCProgram.from_qiskit(circuit).to_qco()
    program.run_pass_pipeline(pipeline)
    restored = program.to_qiskit()

    assert restored.parameters == circuit.parameters
    if pipeline == "fuse-single-qubit-unitary-runs":
        assert set(restored.count_ops()) <= {"rz", "ry"}
    for values in ({theta: 0.0, phi: np.pi}, {theta: -1.2, phi: 0.37}):
        np.testing.assert_allclose(
            Operator(restored.assign_parameters(values)).data,
            Operator(circuit.assign_parameters(values)).data,
            atol=1e-12,
            rtol=0,
        )


@pytest.mark.parametrize(
    "pipeline",
    [
        "mqt-qco-default",
        "fuse-single-qubit-unitary-runs{basis=zsxx}",
        "fuse-single-qubit-unitary-runs{basis=r}",
        "fuse-single-qubit-unitary-runs{basis=gpi}",
    ],
)
def test_symbolic_controlled_rotations_round_trip(pipeline: str) -> None:
    """Preserve relative phase and gate order under controls, inverses and nested powers."""
    theta = Parameter("theta")
    circuit = QuantumCircuit(2)
    circuit.crx(theta, 0, 1)
    circuit.cry(0.2, 0, 1)
    circuit.append(AnnotatedOperation(library.RXGate(theta), [InverseModifier(), PowerModifier(1.0)]), [0])
    circuit.rz(theta, 1)
    circuit.append(AnnotatedOperation(library.RYGate(theta), [PowerModifier(1.0), PowerModifier(-1.0)]), [1])
    program = QCProgram.from_qiskit(circuit).to_qco()
    program.run_pass_pipeline(pipeline)
    restored = program.to_qiskit()

    values = {theta: 0.37}
    np.testing.assert_allclose(
        Operator(restored.assign_parameters(values)).data,
        Operator(circuit.assign_parameters(values)).data,
        atol=1e-12,
        rtol=0,
    )


def test_symbolic_angles_for_qiskit_output() -> None:
    """Keep angles bindable when the output or an attached target requires Qiskit."""
    program = _single_qubit_program(
        ["qc.rx(%theta) %q : !qc.qubit", "qc.ry(%theta) %q : !qc.qubit"],
        arguments='%theta: f64 {mqt.input_name = "theta"}',
    )
    circuit = compile_program(program, output=OutputFormat.QISKIT, copy=True)
    assert circuit.num_parameters == 1

    qiskit_target = TargetEnvironment.from_qiskit(Target.from_configuration(basis_gates=["rx", "ry"], num_qubits=1))
    qpy_target = TargetEnvironment(qiskit_target.target, PayloadSpecification.from_program_format(ProgramFormat.QPY))
    expected = QuantumCircuit(1)
    expected.rx(0.37, 0)
    expected.ry(0.37, 0)
    for environment in (qiskit_target, qpy_target):
        candidate = program.to_qco(copy=True)
        candidate.run_pass_pipeline("mqt-qco-default", target_environment=environment)
        restored = candidate.to_qiskit().assign_parameters([0.37])
        np.testing.assert_allclose(Operator(restored).data, Operator(expected).data, rtol=0, atol=1e-12)

    qco = program.to_qco()
    qco.run_pass_pipeline("merge-single-qubit-rotation-gates")
    assert qco.to_qiskit().num_parameters == 1


@pytest.mark.parametrize("tail", [None, library.RXGate, library.RYGate])
def test_rotation_merge_retains_custom_gate_parameters(tail: type[library.RXGate | library.RYGate] | None) -> None:
    """Keep positional arguments bindable through QPY and a second import after cancellation."""
    theta, phi = Parameter("a"), Parameter("p0")
    definition = QuantumCircuit(1)
    definition.rx(theta, 0)
    definition.rx(-theta, 0)
    values = {theta: 0.2}
    if tail is not None:
        definition.append(tail(phi), [0])
        values[phi] = 0.37
    circuit = QuantumCircuit(1)
    circuit.append(definition.to_gate(), [0])
    program = QCProgram.from_qiskit(circuit).to_qco()
    program.run_pass_pipeline("merge-single-qubit-rotation-gates")
    stream = BytesIO()
    qpy.dump(program.to_qiskit(), stream, version=17)
    stream.seek(0)
    (loaded,) = qpy.load(stream)
    expected = Operator(circuit.assign_parameters(values)).data
    for restored in (loaded, QCProgram.from_qiskit(loaded).to_qiskit()):
        assert restored.parameters == circuit.parameters
        assert restored.data[0].operation.params == circuit.data[0].operation.params
        assert restored.data[0].operation.definition.size() == (0 if tail is None else 1)
        np.testing.assert_allclose(Operator(restored.assign_parameters(values)).data, expected, atol=1e-12, rtol=0)


@pytest.mark.parametrize("nested", [False, True])
def test_merged_gate_arguments_avoid_name_conflicts(*, nested: bool) -> None:
    """Bind a merged expression without shadowing a caller's other argument."""
    a, b = (Parameter("a"), Parameter("b")) if nested else (Parameter("p1"), Parameter("p2"))
    body = QuantumCircuit(1)
    body.p(a, 0)
    body.p(b, 0)
    if nested:
        inner = Gate("inner", 1, [b, a])
        inner.definition = body
        body = QuantumCircuit(1)
        body.append(inner, [0])
    circuit = QuantumCircuit(1)
    circuit.append(body.to_gate(), [0])
    program = QCProgram.from_qiskit(circuit).to_qco()
    program.run_pass_pipeline("merge-single-qubit-rotation-gates")
    restored = program.to_qiskit()

    assert restored.data[0].operation.params == [a, b]
    values = {a: 0.2, b: -0.37}
    np.testing.assert_allclose(
        Operator(restored.assign_parameters(values)).data,
        Operator(circuit.assign_parameters(values)).data,
        atol=1e-12,
        rtol=0,
    )


def test_fusion_cancels_rotations_with_reused_custom_gate_parameter() -> None:
    """Cancel opposite RX gates before synthesizing the remaining RY in the ZYZ basis."""
    theta = Parameter("theta")
    definition = QuantumCircuit(1)
    definition.rx(theta, 0)
    definition.rx(-theta, 0)
    definition.ry(theta, 0)
    circuit = QuantumCircuit(1)
    circuit.append(definition.to_gate(), [0])
    program = QCProgram.from_qiskit(circuit).to_qco()
    program.run_pass_pipeline("fuse-single-qubit-unitary-runs{basis=zyz}")
    restored = program.to_qiskit()
    assert restored.data[0].operation.definition.size() == 1
    np.testing.assert_allclose(
        Operator(restored.assign_parameters({theta: 0.37})).data,
        Operator(library.RYGate(0.37)).data,
        atol=1e-12,
        rtol=0,
    )


def test_mixed_rotations_with_local_parameters_round_trip() -> None:
    """Preserve both the loop parameter and a custom gate's local parameter."""
    angle = Parameter("angle")
    definition = QuantumCircuit(1)
    definition.rx(angle, 0)
    definition.ry(0.2, 0)
    circuit = QuantumCircuit(1)
    with circuit.for_loop(range(3), None, None, None, None, label=None) as index:
        circuit.rx(index, 0)
        circuit.ry(0.2, 0)
        circuit.append(definition.to_gate(), [0])
    program = QCProgram.from_qiskit(circuit).to_qco()
    program.run_pass_pipeline("merge-single-qubit-rotation-gates")
    restored = program.to_qiskit()

    loop = restored.data[0].operation
    assert loop.blocks[0].parameters == {loop.params[1], angle}


def test_original_parameter_identity_is_shared_in_control_flow() -> None:
    """Preserve free parameter identity in sibling conditional blocks."""
    theta = Parameter("theta")
    circuit = QuantumCircuit(1, 1, global_phase=theta / 2)
    circuit.rz(theta, 0)
    with circuit.if_test((circuit.clbits[0], True)) as else_:
        circuit.rx(theta + 1, 0)
    with else_:
        circuit.ry(theta / 2, 0)
    restored = QCProgram.from_qiskit(circuit).to_qco().to_qiskit()

    assert restored.parameters == {theta}
    assert isinstance(restored.global_phase, ParameterExpression)
    assert restored.global_phase.parameters == {theta}
    assert restored.data[0].operation.params[0] == theta
    for block in restored.data[1].operation.blocks:
        assert block.parameters == {theta}
    assert not restored.assign_parameters({theta: 0.2}).parameters


def test_original_parameter_vector_binds_after_mlir_round_trip() -> None:
    """Preserve vector element and root UUIDs, including unused elements."""
    vector = ParameterVector("theta", 12)
    circuit = QuantumCircuit(1, global_phase=vector[0])
    circuit.rx(vector[10] + vector[2], 0)
    program = QCProgram.from_qiskit(circuit).to_qco()
    restored = QCProgram.from_mlir_str(program.to_qc().ir).to_qiskit()

    assert restored.parameters == {vector[0], vector[2], vector[10]}
    assert [parameter.index for parameter in restored.parameters] == [0, 2, 10]
    restored_vector = next(iter(restored.parameters)).vector
    assert restored_vector.uuid == vector.uuid
    assert list(restored_vector) == list(vector)
    values = [0.01 * index for index in range(12)]
    assert np.allclose(
        Operator(restored.assign_parameters({vector: values}, strict=False)).data,
        Operator(circuit.assign_parameters({vector: values}, strict=False)).data,
    )


@pytest.mark.parametrize("second_identity", [1, 2])
def test_vector_input_id_consistency(second_identity: int) -> None:
    """Support opaque group names but require one root UUID per vector."""
    program = QCProgram.from_mlir_str(
        """module {
  func.func @main(
      %a: f64 {mqt.input_name = "v[0]", mqt.input_id = 0 : i128,
               mqt.parameter_group = {identity = "opaque", name = "v", index = 0 : i64, size = 2 : i64}},
      %b: f64 {mqt.input_name = "v[1]", mqt.input_id = SECOND : i128,
               mqt.parameter_group = {identity = "opaque", name = "v", index = 1 : i64, size = 2 : i64}})
      attributes {mqt.entry_point} {
    %q = qc.alloc : !qc.qubit
    qc.rx(%a) %q : !qc.qubit
    qc.rz(%b) %q : !qc.qubit
    qc.dealloc %q : !qc.qubit
    return
  }
}""".replace("SECOND", str(second_identity))
    )
    if second_identity == 1:
        restored = program.to_qiskit()
        assert [parameter.uuid.int for parameter in restored.parameters] == [0, 1]
    else:
        with pytest.raises(RuntimeError, match="inconsistent parameter-vector input identities"):
            program.to_qiskit()


def test_parameter_vector_is_shared_across_sibling_blocks() -> None:
    """Restore one vector across parent and sibling control-flow blocks."""
    vector = ParameterVector("theta", 2)
    circuit = QuantumCircuit(1, 1)
    circuit.rz(vector[0], 0)
    with circuit.if_test((circuit.clbits[0], True)) as else_:
        circuit.rx(vector[0], 0)
    with else_:
        circuit.ry(vector[1], 0)

    restored = QCProgram.from_qiskit(circuit).to_qiskit()

    root_parameter = restored.data[0].operation.params[0]
    blocks = restored.data[1].operation.blocks
    parameters = [root_parameter, *(block.data[0].operation.params[0] for block in blocks)]
    assert [parameter.index for parameter in parameters] == [0, 0, 1]
    restored.assign_parameters({parameters[0].vector: [0.25, 0.5]}, inplace=True)
    assert not restored.parameters


def test_distinct_parameter_vectors_with_the_same_name_remain_distinct() -> None:
    """Keep opaque group identity when vector display names coincide."""
    first = ParameterVector("theta", 3)
    second = ParameterVector("theta", 3)
    circuit = QuantumCircuit(1)
    circuit.rx(first[0], 0)
    circuit.ry(second[2], 0)

    restored = QCProgram.from_qiskit(circuit).to_qiskit()

    parameters = list(restored.parameters)
    assert [parameter.index for parameter in parameters] == [0, 2]
    assert parameters[0].vector.uuid != parameters[1].vector.uuid
    assert Operator(restored.assign_parameters([0.2, 0.7])).equiv(Operator(circuit.assign_parameters([0.2, 0.7])))


def test_parameter_vector_uses_must_match_their_declaration() -> None:
    """Qiskit accepts conflicting uses under one name and UUID."""
    vector = ParameterVector("theta", 2)
    element = vector[0]
    for other in (Parameter(element.name, uuid=element.uuid), ParameterVector("theta", 3, uuid=vector.uuid)[0]):
        circuit = QuantumCircuit(1)
        circuit.rx(element, 0)
        circuit.ry(other, 0)
        with pytest.raises(RuntimeError, match="conflicting group metadata"):
            QCProgram.from_qiskit(circuit)


def test_loop_parameters_share_the_vector_registry() -> None:
    """A bound parameter must agree with declarations outside its loop."""
    vector = ParameterVector("theta", 2)
    circuit = QuantumCircuit(1)
    circuit.rx(vector[0], 0)
    other = ParameterVector("theta", 3, uuid=vector.uuid)[1]
    with circuit.for_loop(range(2), other, None, None, None, label=None):
        circuit.ry(other, 0)
    with pytest.raises(RuntimeError, match="one Qiskit parameter group has conflicting metadata"):
        QCProgram.from_qiskit(circuit)


def test_standalone_bracket_parameter_names_remain_standalone() -> None:
    """Do not infer an input group from a standalone parameter's name."""
    theta_ten = Parameter("theta[10]")
    theta_two = Parameter("theta[2]")
    circuit = QuantumCircuit(1)
    circuit.rx(theta_ten, 0)
    circuit.ry(theta_two, 0)

    restored = QCProgram.from_qiskit(circuit).to_qiskit()

    assert all(not isinstance(parameter, ParameterVectorElement) for parameter in restored.parameters)
    assert {parameter.name for parameter in restored.parameters} == {"theta[2]", "theta[10]"}
    values = [0.1, 0.2]
    assert Operator(restored.assign_parameters(values)).equiv(Operator(circuit.assign_parameters(values)))


@pytest.mark.parametrize("early_exit", [False, True])
def test_parameter_vector_element_is_valid_loop_parameter(*, early_exit: bool) -> None:
    """Preserve a vector-element loop symbol as a lexical parameter."""
    iteration = ParameterVector("iteration", 4)[2]
    circuit = QuantumCircuit(1, 1)
    with circuit.for_loop(range(3), iteration, None, None, None, label=None):
        circuit.rx(iteration, 0)
        if early_exit:
            circuit.measure(0, 0)
            with circuit.if_test((circuit.clbits[0], True)):
                circuit.break_loop()

    program = QCProgram.from_qiskit(circuit)
    assert program.ir.count("mqt.parameter_group") == 1
    restored_circuits = (
        program.to_qiskit(copy=True),
        program.to_qco().to_qiskit(),
    )
    for restored in restored_circuits:
        restored_loop = next(item.operation for item in restored.data if item.operation.name == "for_loop")
        restored_parameter = restored_loop.params[1]
        assert restored_parameter.vector.name == "iteration"
        assert restored_parameter.index == 2
        assert len(restored_parameter.vector) == 4
        assert set(restored_loop.blocks[0].parameters) == {restored_parameter}
        assert not restored.parameters


@pytest.mark.parametrize(("size", "index"), [(0, 0), (1, 1)])
def test_parameter_vector_element_outside_current_size_round_trips(size: int, index: int) -> None:
    """Preserve a vector element outside its vector's current size."""
    vector = ParameterVector("theta", size)
    circuit = QuantumCircuit(1)
    circuit.rx(ParameterVectorElement(vector, index), 0)

    restored = QCProgram.from_qiskit(circuit).to_qiskit()

    restored_element = next(iter(restored.parameters))
    assert restored_element.index == index
    assert len(restored_element.vector) == size


@pytest.mark.parametrize("sizes", [[65_537], [32_769, 32_769]])
def test_parameter_vector_size_limits_on_import(sizes: list[int]) -> None:
    """Bound individual and aggregate vector metadata before MLIR creation."""
    circuit = QuantumCircuit(1)
    for index, size in enumerate(sizes):
        circuit.rx(ParameterVector(f"theta{index}", size)[0], 0)

    with pytest.raises(RuntimeError, match="across all distinct"):
        QCProgram.from_qiskit(circuit)


@pytest.mark.parametrize(
    ("sizes", "shared_group_id", "message"),
    [
        ([65_537], None, "across all distinct"),
        ([32_769, 32_769], None, "across all distinct"),
        ([1, 2], 0, "conflicting metadata"),
    ],
)
def test_parameter_vector_metadata_is_preflighted(sizes: list[int], shared_group_id: int | None, message: str) -> None:
    """Validate vector consistency and resource bounds before allocation."""
    arguments = []
    gates = []
    for index, size in enumerate(sizes):
        arguments.append(
            f'%theta{index}: f64 {{mqt.input_name = "theta{index}[0]", '
            f'mqt.parameter_group = {{identity = "group{index if shared_group_id is None else shared_group_id}", '
            f'name = "theta{index}", index = 0 : i64, size = {size} : i64}}}}'
        )
        gates.append(f"    qc.rx(%theta{index}) %q : !qc.qubit")
    program = QCProgram.from_mlir_str(
        "module {\n"
        f"  func.func @main({', '.join(arguments)}) attributes {{mqt.entry_point}} {{\n"
        "    %q = qc.alloc : !qc.qubit\n" + "\n".join(gates) + "\n    qc.dealloc %q : !qc.qubit\n"
        "    return\n"
        "  }\n"
        "}\n"
    )

    with pytest.raises(RuntimeError, match=message):
        program.to_qiskit()


def test_nested_symbolic_arithmetic_round_trip_with_shared_global_phase() -> None:
    """Preserve nested arithmetic and shared symbols in gates and global phase."""
    theta = Parameter("theta")
    phi = Parameter("phi")
    angle = -((2 - theta) * (phi.sin() + 0.25) / (theta**2 + 1))
    circuit = QuantumCircuit(1, global_phase=theta + phi)
    circuit.ry(angle, 0)
    circuit.rz(theta + phi, 0)

    program = QCProgram.from_qiskit(circuit)
    restored = program.to_qiskit()

    assert {parameter.name for parameter in restored.parameters} == {"phi", "theta"}
    assert len(restored.parameters) == 2
    values = {phi: 0.4, theta: -0.3}
    assert np.allclose(
        Operator(restored.assign_parameters(values)).data,
        Operator(circuit.assign_parameters(values)).data,
    )


@pytest.mark.parametrize(
    ("operation", "value"),
    [
        (lambda parameter: 2 + parameter, 0.25),
        (lambda parameter: 2 - parameter, 0.25),
        (lambda parameter: 2 * parameter, 0.25),
        (lambda parameter: 2 / parameter, 0.75),
        (lambda parameter: 2**parameter, -0.5),
        (lambda parameter: parameter.sin(), 0.2),
        (lambda parameter: parameter.cos(), 0.2),
        (lambda parameter: parameter.tan(), 0.2),
        (lambda parameter: parameter.arcsin(), 0.2),
        (lambda parameter: parameter.arccos(), 0.2),
        (lambda parameter: parameter.arctan(), 0.2),
        (lambda parameter: parameter.exp(), 0.2),
        (lambda parameter: parameter.log(), 1.2),
        (abs, -0.2),
        (lambda parameter: parameter.conjugate(), 0.2),
    ],
    ids=[
        "reverse-add",
        "reverse-subtract",
        "reverse-multiply",
        "reverse-divide",
        "reverse-power",
        "sin",
        "cos",
        "tan",
        "arcsin",
        "arccos",
        "arctan",
        "exp",
        "log",
        "abs",
        "conjugate",
    ],
)
def test_symbolic_operations_round_trip(operation: Callable[[Parameter], ParameterExpression], value: float) -> None:
    """Preserve reflected arithmetic and supported unary parameter functions."""
    theta = Parameter("theta")
    circuit = QuantumCircuit(1)
    circuit.rx(operation(theta), 0)

    restored = QCProgram.from_qiskit(circuit).to_qiskit()

    values = {theta: value}
    assert np.allclose(
        Operator(restored.assign_parameters(values)).data,
        Operator(circuit.assign_parameters(values)).data,
    )


def test_partially_bound_symbolic_expression_round_trip() -> None:
    """Keep the unbound parameter after partially binding an expression."""
    theta = Parameter("theta")
    phi = Parameter("phi")
    angle = (theta * phi + phi.sin()).bind({theta: 0.5})
    circuit = QuantumCircuit(1)
    circuit.ry(angle, 0)

    restored = QCProgram.from_qiskit(circuit).to_qiskit()

    assert {parameter.name for parameter in restored.parameters} == {"phi"}
    values = {phi: 0.4}
    assert np.allclose(
        Operator(restored.assign_parameters(values)).data,
        Operator(circuit.assign_parameters(values)).data,
    )


@pytest.mark.parametrize("cleanup", [False, True])
def test_float_castable_symbolic_expression_keeps_parameter_identity(*, cleanup: bool) -> None:
    """Preserve live parameter identity and values through normalization."""
    theta = Parameter("theta")
    angle = (theta - theta) + 2
    assert angle.parameters == {theta}
    assert float(angle) == pytest.approx(2)
    circuit = QuantumCircuit(1)
    circuit.rz(angle, 0)

    program = QCProgram.from_qiskit(circuit)
    if cleanup:
        program.cleanup()
    source_ir = program.ir
    restored = program.to_qiskit(copy=True)

    assert 'mqt.input_name = "theta"' in program.ir
    assert {parameter.name for parameter in restored.parameters} == {"theta"}
    for value in (-0.5, 0.0, 1.25):
        values = {theta: value}
        assert np.allclose(
            Operator(restored.assign_parameters(values)).data,
            Operator(circuit.assign_parameters(values)).data,
        )
    assert program.ir == source_ir


def test_parameterized_custom_definition_round_trip() -> None:
    """Substitute symbolic call parameters while preserving its definition."""
    formal = Parameter("formal")
    definition = QuantumCircuit(1)
    definition.rx(formal + 1, 0)
    custom = definition.to_gate(label="symbolic")
    circuit = QuantumCircuit(1)
    circuit.append(custom, [0])
    theta = Parameter("theta")
    circuit.assign_parameters({formal: theta + 0.25}, inplace=True)

    restored = QCProgram.from_qiskit(circuit).to_qiskit()

    assert {parameter.name for parameter in restored.parameters} == {"theta"}
    values = {theta: -0.2}
    assert np.allclose(
        Operator(restored.assign_parameters(values)).data,
        Operator(circuit.assign_parameters(values)).data,
    )


def test_manual_arith_and_math_parameter_expression_exports_to_qiskit() -> None:
    """Reconstruct an expression from generic Arith and Math operations."""
    program = _single_qubit_program(
        [
            "%offset = arith.constant 5.000000e-01 : f64",
            "%sum = arith.addf %theta, %offset : f64",
            "%angle = math.sin %sum : f64",
            "qc.rz(%angle) %q : !qc.qubit",
            "qc.rx(%sum) %q : !qc.qubit",
            "qc.ry(%angle) %q : !qc.qubit",
        ],
        arguments='%theta: f64 {mqt.input_name = "theta"}',
    )

    restored = program.to_qiskit()

    theta = next(iter(restored.parameters))
    bound = restored.assign_parameters({theta: 0.25})
    assert [item.operation.params[0] for item in bound.data] == pytest.approx([np.sin(0.75), 0.75, np.sin(0.75)])


def _wide_parameter_expression_program(term_count: int, *, shared: bool) -> QCProgram:
    """Build a balanced ``sin(left) + cos(right)`` tree with ``term_count`` leaves.

    Returns:
        A QC program with a wide scalar parameter-expression graph.
    """
    lines: list[str] = []
    subtrees: dict[int, str] = {}

    def build(leaves: int) -> str:
        if leaves == 1:
            return "%theta"
        if shared and leaves in subtrees:
            return subtrees[leaves]
        left = build(leaves // 2)
        right = build(leaves - leaves // 2)
        value = f"%sum{len(lines)}"
        lines.extend([
            f"{value}_left = math.sin {left} : f64",
            f"{value}_right = math.cos {right} : f64",
            f"{value} = arith.addf {value}_left, {value}_right : f64",
        ])
        if shared:
            subtrees[leaves] = value
        return value

    lines.append(f"qc.rz({build(term_count)}) %q : !qc.qubit")
    return _single_qubit_program(lines, arguments='%theta: f64 {mqt.input_name = "theta"}')


@pytest.mark.parametrize(
    ("term_count", "supported", "shared"),
    [(8192, True, True), (8193, False, True), (10924, False, False)],
    ids=["within-budget", "expanded-tree", "unique-ssa-graph"],
)
def test_export_parameter_expression_budget_preserves_source(term_count: int, *, supported: bool, shared: bool) -> None:
    """Bound normalized trees and compiler SSA traversal before Qiskit construction."""
    # The tree has 4 * term_count - 3 expanded nodes. Without sharing it has 3 * term_count - 3 operations.
    program = _wide_parameter_expression_program(term_count, shared=shared)
    source_ir = program.ir

    if supported:
        result = program.to_qiskit(copy=True)
        theta = next(iter(result.parameters))
        angle = 1e-5
        for _ in range(term_count.bit_length() - 1):
            angle = np.sin(angle) + np.cos(angle)
        expected = QuantumCircuit(1)
        expected.rz(angle, 0)
        assert np.allclose(Operator(result.assign_parameters({theta: 1e-5})).data, Operator(expected).data)
    else:
        with pytest.raises(RuntimeError, match="exceeds the supported 32768-node size"):
            program.to_qiskit(copy=True)

    assert program.ir == source_ir


def test_unsupported_scalar_operation_fails_export_without_mutation() -> None:
    """Reject an unsupported f64 producer before changing the source program."""
    program = _single_qubit_program(
        [
            "%angle = math.sqrt %theta : f64",
            "qc.rz(%angle) %q : !qc.qubit",
        ],
        arguments='%theta: f64 {mqt.input_name = "theta"}',
    )
    source_ir = program.ir

    with pytest.raises(
        RuntimeError,
        match=r"Qiskit circuit export does not support scalar parameter operation 'math\.sqrt'",
    ):
        program.to_qiskit(copy=True)

    assert program.ir == source_ir


def test_same_name_free_and_bound_parameters_are_rejected() -> None:
    """Require free and lexically bound parameters to have unique names."""
    global_parameter = Parameter("theta")
    loop_parameter = Parameter("theta")
    body = QuantumCircuit(1)
    body.ry(global_parameter, 0)
    circuit = QuantumCircuit(1)
    with pytest.warns(UserWarning, match="loop_parameter was not found"):
        circuit.for_loop(range(2), loop_parameter, body, [0], [], label=None)
    source_data = list(circuit.data)

    with pytest.raises(RuntimeError, match="distinct parameters with the same name"):
        QCProgram.from_qiskit(circuit)

    assert list(circuit.data) == source_data
    assert circuit.parameters == {global_parameter}


@pytest.mark.parametrize("shared", [False, True])
def test_bound_parameter_names_are_unique_across_scopes(*, shared: bool) -> None:
    """Reuse a binder across scopes while rejecting different same-name IDs."""
    first = Parameter("index")
    first_body = QuantumCircuit(1)
    first_body.rx(first, 0)
    second = first if shared else Parameter("index")
    second_body = QuantumCircuit(1)
    second_body.ry(second, 0)
    circuit = QuantumCircuit(1)
    circuit.for_loop(range(2), first, first_body, [0], [], label=None)
    circuit.for_loop(range(2), second, second_body, [0], [], label=None)
    source_data = list(circuit.data)

    if shared:
        restored = QCProgram.from_qiskit(circuit).to_qiskit()
        expected = QuantumCircuit(1)
        expected.rx(1, 0)
        expected.ry(1, 0)
        np.testing.assert_allclose(simulate(restored), Statevector(expected).data, atol=1e-12, rtol=0)
    else:
        with pytest.raises(RuntimeError, match="distinct parameters with the same name"):
            QCProgram.from_qiskit(circuit)

    assert list(circuit.data) == source_data
    assert not circuit.parameters


def test_duplicate_named_symbolic_inputs_are_invalid_qc_ir() -> None:
    """Reject duplicate program input names when parsing QC IR."""
    with pytest.raises(RuntimeError, match="duplicate program name 'theta'"):
        _single_qubit_program(
            [
                "qc.rx(%first) %q : !qc.qubit",
                "qc.rz(%second) %q : !qc.qubit",
            ],
            arguments='%first: f64 {mqt.input_name = "theta"}, %second: f64 {mqt.input_name = "theta"}',
        )


def test_parameter_and_register_names_must_be_unique() -> None:
    """Reject a parameter and register that share one program name."""
    theta = Parameter("theta")
    register = QuantumRegister(1, "theta")
    circuit = QuantumCircuit(register)
    circuit.rx(theta, register[0])
    source_data = list(circuit.data)

    with pytest.raises(RuntimeError, match="unique parameter and register names"):
        QCProgram.from_qiskit(circuit)

    assert list(circuit.data) == source_data

    loop = QuantumCircuit(1)
    loop.add_register(ClassicalRegister(1, "theta"))
    with loop.for_loop(range(2), theta):
        loop.rx(theta, 0)
    with pytest.raises(RuntimeError, match="unique parameter and register names"):
        QCProgram.from_qiskit(loop)

    with pytest.raises(RuntimeError, match="duplicate program name 'theta'"):
        QCProgram.from_mlir_str(
            """module {
  func.func @main(%theta: f64 {mqt.input_name = "theta"}) attributes {mqt.entry_point} {
    %q = memref.alloc() {mqt.register_name = "theta"} : memref<1x!qc.qubit>
    memref.dealloc %q : memref<1x!qc.qubit>
    return
  }
}
"""
        )


def test_parameter_names_with_null_characters_fail_closed() -> None:
    """Reject names that the Qiskit C API would silently truncate."""
    parameter = Parameter("before\0after")
    circuit = QuantumCircuit(1)
    circuit.rz(parameter, 0)
    source_data = list(circuit.data)

    with pytest.raises(RuntimeError, match="names cannot contain null characters"):
        QCProgram.from_qiskit(circuit)

    assert list(circuit.data) == source_data

    with pytest.raises(RuntimeError, match="must not contain a null character"):
        _single_qubit_program(
            ["qc.rz(%theta) %q : !qc.qubit"],
            arguments='%theta: f64 {mqt.input_name = "before\\00after"}',
        )


def test_named_symbolic_input_exports_to_qiskit() -> None:
    """Reconstruct a direct Qiskit parameter from a named f64 input."""
    symbolic = _single_qubit_program(
        ["qc.rx(%theta) %q : !qc.qubit"],
        arguments='%theta: f64 {mqt.input_name = "theta"}',
    )
    restored = symbolic.to_qiskit()

    assert [parameter.name for parameter in restored.parameters] == ["theta"]
    assert restored.data[0].operation.params[0] == next(iter(restored.parameters))


def test_unused_named_symbolic_input_is_omitted_without_mutation() -> None:
    """Omit dead entry inputs while preserving live parameter identity."""
    live = Parameter("live")
    program = _single_qubit_program(
        ["qc.rx(%live) %q : !qc.qubit"],
        arguments=(
            '%theta: f64 {mqt.input_name = "theta"}, '
            f'%live: f64 {{mqt.input_name = "live", mqt.input_id = {live.uuid.int} : i128}}'
        ),
    )
    source_ir = program.ir
    restored = program.to_qiskit(copy=True)

    assert list(restored.parameters) == [live]
    bound = restored.assign_parameters({live: 0.37, Parameter("theta"): 0.2}, strict=False)
    assert bound.data[0].operation.params == [0.37]
    assert program.ir == source_ir


def test_unnamed_runtime_input_is_rejected_on_export() -> None:
    """Do not infer source semantics for arbitrary runtime inputs."""
    runtime = _single_qubit_program(
        ["qc.rx(%theta) %q : !qc.qubit"],
        arguments="%theta: f64",
    )

    with pytest.raises(RuntimeError, match="requires named f64 program inputs"):
        runtime.to_qiskit()


def test_named_non_f64_runtime_input_is_rejected_on_export() -> None:
    """Reject a named compiler input whose type cannot represent a parameter."""
    runtime = _single_qubit_program(
        ["qc.x %q : !qc.qubit"],
        arguments='%count: i64 {mqt.input_name = "count"}',
    )
    source_ir = runtime.ir

    with pytest.raises(RuntimeError, match="requires named f64 program inputs"):
        runtime.to_qiskit(copy=True)

    assert runtime.ir == source_ir


@pytest.mark.parametrize(("site_id", "quantity"), [(2**32 - 1, "target qubit count"), (2**63 - 1, "target site index")])
def test_target_aware_qiskit_export_rejects_unrepresentable_site_ids(site_id: int, quantity: str) -> None:
    """Both the site index and the number of wires must fit Qiskit's register."""
    target = CompilerTarget(
        [CompilerTarget.Site(10), CompilerTarget.Site(site_id)],
        name="sparse target",
        connectivity=CompilerTarget.Connectivity.all_to_all(),
        native_operations=CompilerTarget.NativeOperations.unrestricted(),
    )
    assert target.max_site_id == site_id
    program = QCProgram.from_mlir_str(
        """module {
  func.func @main() attributes {mqt.entry_point} {
    %q = qc.static 10 : !qc.qubit
    qc.x %q : !qc.qubit
    return
  }
}
"""
    )

    with pytest.raises(RuntimeError, match=f"{quantity} cannot be represented by Qiskit"):
        program.to_qiskit(target=target)


def test_device_register_respects_declared_names() -> None:
    """An output named q survives physical export and re-import."""
    program = QCProgram.from_openqasm_str("OPENQASM 3.0; output bit q; x $0; q = measure $0;")
    target = CompilerTarget(
        1,
        connectivity=CompilerTarget.Connectivity.all_to_all(),
        native_operations=CompilerTarget.NativeOperations.unrestricted(),
    )
    circuit = program.to_qiskit(target=target)
    assert circuit.cregs[0].name == "q"
    assert sample(QCProgram.from_qiskit(circuit), shots=1, seed=1) == {"1": 1}


def test_target_aware_qiskit_export_rejects_unknown_site() -> None:
    """Reject a static site that is absent from the compiler target."""
    target = CompilerTarget(
        [CompilerTarget.Site(10), CompilerTarget.Site(20)],
        name="sparse target",
        connectivity=CompilerTarget.Connectivity.all_to_all(),
        native_operations=CompilerTarget.NativeOperations.unrestricted(),
    )
    program = QCProgram.from_mlir_str(
        """module {
  func.func @main() attributes {mqt.entry_point} {
    %q = qc.static 30 : !qc.qubit
    qc.x %q : !qc.qubit
    return
  }
}
"""
    )

    with pytest.raises(RuntimeError, match="QC static qubit is not a site of the supplied compiler target"):
        program.to_qiskit(target=target)


@pytest.mark.parametrize(
    "allocation",
    [
        """%q = qc.alloc : !qc.qubit
    qc.x %q : !qc.qubit
    qc.dealloc %q : !qc.qubit""",
        """%c0 = arith.constant 0 : index
    %q = memref.alloc() : memref<2x!qc.qubit>
    %q0 = memref.load %q[%c0] : memref<2x!qc.qubit>
    qc.x %q0 : !qc.qubit
    memref.dealloc %q : memref<2x!qc.qubit>""",
    ],
    ids=["scalar", "register"],
)
def test_target_aware_qiskit_export_rejects_dynamic_qubits(allocation: str) -> None:
    """Require target-aware export inputs to use static qubits."""
    target = CompilerTarget(
        2,
        connectivity=CompilerTarget.Connectivity.all_to_all(),
        native_operations=CompilerTarget.NativeOperations.unrestricted(),
    )
    program = QCProgram.from_mlir_str(
        f"""module {{
  func.func @main() attributes {{mqt.entry_point}} {{
    {allocation}
    return
  }}
}}
"""
    )

    with pytest.raises(RuntimeError, match="target-aware Qiskit export requires statically mapped qubits"):
        program.to_qiskit(target=target)


@pytest.mark.parametrize("version", [0x020400F0, 0x020500C1, 0x030000F0])
def test_unknown_version_is_rejected(monkeypatch: pytest.MonkeyPatch, version: int) -> None:
    """Reject unsupported native API versions before accessing their tables."""
    capi = importlib.import_module("qiskit._accelerate.capi")

    monkeypatch.setattr(capi, "API_VERSION", version)
    with pytest.raises(RuntimeError, match=r"supported versions: >=2\.5\.0,<3\.0\.0"):
        QCProgram.from_qiskit(QuantumCircuit(1))


@pytest.mark.parametrize("version", [-1, 2**32, None, "2.6.0", True])
def test_invalid_native_version_is_rejected(monkeypatch: pytest.MonkeyPatch, version: object) -> None:
    """Require a supported unsigned native version before capsule access."""
    capi = importlib.import_module("qiskit._accelerate.capi")

    monkeypatch.setattr(capi, "API_VERSION", version)
    with pytest.raises(RuntimeError):
        QCProgram.from_qiskit(QuantumCircuit(1))


def test_mismatched_native_version_is_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    """Check the advertised API against the loaded capsule, then recover."""
    capi = importlib.import_module("qiskit._accelerate.capi")

    circuit = QuantumCircuit(1)
    circuit.rx(0.25, 0)
    with monkeypatch.context() as patched:
        patched.setattr(capi, "API_VERSION", capi.API_VERSION + 0x100)
        with pytest.raises(RuntimeError, match="C API capsule version does not match"):
            QCProgram.from_qiskit(circuit)

    restored = QCProgram.from_qiskit(circuit).to_qiskit()
    assert np.allclose(Operator(restored).data, Operator(circuit).data)


def test_native_version_controls_adapter_selection(monkeypatch: pytest.MonkeyPatch) -> None:
    """The Python display version does not override the native ABI identity."""
    monkeypatch.setattr(qiskit, "__version__", "2.99.0.dev0+downstream")
    circuit = QuantumCircuit(1)
    circuit.rx(0.25, 0)
    restored = QCProgram.from_qiskit(circuit).to_qiskit()
    assert np.allclose(Operator(restored).data, Operator(circuit).data)


@pytest.mark.parametrize("first_module", ["dd", "qdmi", "mlir"])
def test_native_binding_import_does_not_import_qiskit(first_module: str) -> None:
    """Keep optional integrations lazy regardless of the first native module."""
    script = """
import importlib.abc
import sys

class RejectQiskit(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path, target=None):
        if fullname == "qiskit" or fullname.startswith("qiskit."):
            raise AssertionError("MLIR binding attempted to import Qiskit")
        return None

blocker = RejectQiskit()
sys.meta_path.insert(0, blocker)
importlib.import_module("mqt.core." + sys.argv[1])
if sys.argv[1] == "dd":
    assert "mqt.core._qdmi_discovery" not in sys.modules
if sys.argv[1] == "qdmi":
    from mqt.core.qdmi import ProgramFormat, open_ddsim_device
    assert "mqt.core.mlir" not in sys.modules
    device = open_ddsim_device(1)
    source = "OPENQASM 3.0; qubit q; bit c = measure q;"
    raw = device.submit_job(source, ProgramFormat.QASM3, num_shots=1)
    assert raw.wait()
    assert "mqt.core.mlir" not in sys.modules
import mqt.core.mlir
assert "mqt.core._qdmi_discovery" in sys.modules
assert "qiskit" not in sys.modules

if sys.argv[1] == "qdmi":
    job = mqt.core.mlir.submit_program(source, target=device, num_shots=2)
    assert job.wait()
    assert job.get_counts() == {"0": 2}

if sys.argv[1] == "mlir":
    # Every case reaches the same state here, so check the deferred integration once.
    sys.meta_path.remove(blocker)
    from qiskit import QuantumCircuit
    from mqt.core.mlir import OutputFormat, compile_program, sample
    circuit = QuantumCircuit(1)
    circuit.x(0)
    assert sample(circuit, shots=1) == {"1": 1}
    programs = compile_program([circuit], output=OutputFormat.QC_IMPORT)
    assert sample(programs[0], shots=1) == {"1": 1}
"""
    subprocess.run([sys.executable, "-c", script, first_module], check=True)  # ruff: ignore[subprocess-without-shell-equals-true]


@pytest.mark.parametrize("kind", ["quantum_register", "classical_register", "gate", "loop_parameter"])
def test_qiskit_null_names_raise_without_aborting(kind: str) -> None:
    """Reject names before a native CString conversion can terminate Python."""
    if kind == "quantum_register":
        circuit = QuantumCircuit(QuantumRegister(1, "a\0b"))
    elif kind == "classical_register":
        circuit = QuantumCircuit(ClassicalRegister(1, "a\0b"))
    elif kind == "gate":
        circuit = QuantumCircuit(1)
        gate = Gate("a\0b", 1, [])
        gate.definition = QuantumCircuit(1)
        gate.definition.x(0)
        circuit.append(gate, [0])
    else:
        circuit = QuantumCircuit(1)
        with circuit.for_loop(range(2), Parameter("a\0b"), None, None, None, label=None) as index:
            circuit.rx(index, 0)
    with pytest.raises(RuntimeError, match="null characters"):
        QCProgram.from_qiskit(circuit)


@pytest.mark.parametrize(("loop_kind", "width"), [("for", 24), ("while", 16)])
def test_qiskit_loop_carries_many_local_variables(loop_kind: str, width: int) -> None:
    """Preserve each captured value when a loop has many scalar arguments."""
    circuit = QuantumCircuit(1, width)
    flags = [circuit.add_var(f"flag{i}", expr.lift(bool(i % 2))) for i in range(width)]
    loop = (
        circuit.for_loop(range(3), None, None, None, None, label=None)
        if loop_kind == "for"
        else circuit.while_loop((circuit.clbits[0], False), None, None, None, label=None)
    )
    with loop:
        for flag in flags:
            circuit.store(flag, expr.logic_not(flag))
        if loop_kind == "while":
            circuit.x(0)
            circuit.measure(0, 0)
    for bit, flag in zip(circuit.clbits, flags, strict=True):
        circuit.store(bit, flag)

    restored = QCProgram.from_qiskit(circuit).to_qiskit()

    assert sample(restored, shots=1, seed=1) == {"01" * (width // 2): 1}


def test_snapshot_export_survives_cleanup() -> None:
    """Saving a classical value does not depend on unused SCF results."""
    circuit = QuantumCircuit(1, 1)
    circuit.x(0)
    circuit.measure(0, 0)
    snapshot = circuit.add_var("snapshot", expr.lift(circuit.clbits[0]))
    circuit.x(0)
    circuit.measure(0, 0)
    with circuit.if_test(snapshot):
        circuit.x(0)
    circuit.measure(0, 0)
    program = QCProgram.from_qiskit(circuit)
    program.cleanup()
    restored = program.to_qiskit()
    assert sample(restored, shots=1, seed=1) == {"1": 1}


@pytest.mark.parametrize("values", [list(range(70)), [i * i for i in range(70)]])
def test_shallow_list_loop_with_jump_exports(values: list[int]) -> None:
    """Generated dispatch has bounded depth for both regular and irregular lists."""
    circuit = QuantumCircuit(1, 1)
    with circuit.for_loop(values, None, None, None, None, label=None) as index:
        circuit.rz(index, 0)
        circuit.continue_loop()
    circuit.measure(0, 0)
    program = QCProgram.from_qiskit(circuit)
    restored = program.to_qiskit()
    assert sample(restored, shots=1, seed=1) == {"0": 1}


@pytest.mark.parametrize("symbol_position", range(3))
def test_mixed_native_and_symbolic_gate_parameters(symbol_position: int) -> None:
    """Preserve parameter order and identity across native and Python access."""
    theta = Parameter("theta")
    parameters: list[float | Parameter] = [0.125, 0.25, 0.5]
    parameters[symbol_position] = theta
    circuit = QuantumCircuit(1, global_phase=theta / 2)
    circuit.u(parameters[0], parameters[1], parameters[2], 0)
    if qiskit.__version__.startswith("2.6."):
        # Editing this Python cache does not update Qiskit's native circuit data.
        for position, value in enumerate(parameters):
            if isinstance(value, float):
                circuit.data[0].operation.params[position] = value + 1

    restored = QCProgram.from_qiskit(circuit).to_qiskit()

    assert restored.parameters == circuit.parameters
    assert restored.data[0].operation.params == parameters
    assert np.allclose(
        Operator(restored.assign_parameters({theta: 0.75})).data,
        Operator(circuit.assign_parameters({theta: 0.75})).data,
    )


def test_numeric_import_decodes_parameters_at_most_twice(monkeypatch: pytest.MonkeyPatch) -> None:
    """Expansion counting must not repeat primitive parameter decoding."""
    circuit = QuantumCircuit(1)
    for _ in range(8):
        circuit.rx(0.3, 0)
    original = Instruction.params
    reads = 0

    def parameters(instruction: Instruction) -> object:
        nonlocal reads
        reads += 1
        return original.fget(instruction)

    monkeypatch.setattr(Instruction, "params", property(parameters, original.fset))
    assert QCProgram.from_qiskit(circuit).is_valid
    assert reads <= (0 if tuple(map(int, qiskit.__version__.split(".")[:2])) >= (2, 6) else 2 * len(circuit))


@pytest.mark.parametrize("selected", [0, 69, 100])
def test_large_switch_with_jumps_has_bounded_dispatch(selected: int) -> None:
    """Switch dispatch remains shallow and chooses the correct case or default."""
    circuit = QuantumCircuit(1, 8)
    circuit.store(circuit.cregs[0], selected)
    selector = circuit.add_var("selector", expr.lift(circuit.cregs[0]))
    with (
        circuit.for_loop(range(1), None, None, None, None, label=None),
        circuit.switch(selector, None, None, None, label=None) as case,
    ):
        for value in range(70):
            with case(value):
                if value == 69:
                    circuit.x(0)
                circuit.continue_loop()
        with case(CASE_DEFAULT):
            circuit.x(0)
            circuit.continue_loop()
    circuit.measure(0, 0)
    restored = QCProgram.from_qiskit(circuit).to_qiskit()
    assert sample(restored, shots=1, seed=1) == sample(circuit, shots=1, seed=1)


def test_generated_dispatch_counts_toward_nesting_limit() -> None:
    """The nesting budget includes SCF introduced for list dispatch."""
    circuit = QuantumCircuit(1, 1)
    with circuit.for_loop(list(range(70)), None, None, None, None, label=None) as index:
        circuit.rz(index, 0)
        circuit.continue_loop()
    for _ in range(60):
        outer = QuantumCircuit(*circuit.qregs, *circuit.cregs)
        outer.append(IfElseOp((outer.clbits[0], 0), circuit), outer.qubits, outer.clbits)
        circuit = outer
    with pytest.raises(RuntimeError, match="generated control flow exceeds the nesting limit of 64"):
        QCProgram.from_qiskit(circuit)


@pytest.mark.parametrize("values", [[-(1 << 53), 1 << 53], [1 << 53, -(1 << 53)]])
def test_list_range_normalization_preserves_exact_parameter_limits(values: list[int]) -> None:
    """A range's unused endpoint must not reject previously valid list values."""
    circuit = QuantumCircuit(1)
    with circuit.for_loop(values, None, None, None, None, label=None) as index:
        circuit.rx(index, 0)
    program = QCProgram.from_qiskit(circuit)
    assert QCProgram.from_qiskit(program.to_qiskit()).is_valid


@pytest.mark.parametrize("routed", [False, True])
def test_verify_serialized_circuit(monkeypatch: pytest.MonkeyPatch, *, routed: bool) -> None:
    """Check the emitted bytes, including errors introduced after lowering."""
    source = QuantumCircuit(2)
    source.x(0)
    source.cx(0, 1)
    target = Target.from_configuration(basis_gates=["rz", "sx", "x", "cx"], num_qubits=2) if routed else None
    dump = qpy.dump

    def corrupt(circuit: QuantumCircuit, buffer: BytesIO, *, version: int) -> None:
        changed = circuit.copy()
        changed.rz(2e-6, 0)
        dump(changed, buffer, version=version)

    monkeypatch.setattr(qpy, "dump", corrupt)
    with pytest.raises(RuntimeError, match="compilation verification failed: not equivalent"):
        compile_program(source, target=target, output=OutputFormat.QPY, options=CompilationOptions(verify=True))
    approximate = CompilationOptions(verify=True, verification_tolerance=1e-5)
    assert isinstance(compile_program(source, target=target, output=OutputFormat.QPY, options=approximate), bytes)


def test_layout_output_order_round_trip() -> None:
    """A nonidentity Qiskit output order contributes to the final map."""
    virtual = QuantumRegister(3, "source")
    circuit = QuantumCircuit(3)
    circuit.cx(0, 2)
    vars(circuit)["_layout"] = TranspileLayout(
        Layout(dict(zip(virtual, [2, 0, 1], strict=True))),
        dict(zip(virtual, range(3), strict=True)),
        Layout(dict(zip(circuit.qubits, [1, 2, 0], strict=True))),
        _input_qubit_count=3,
        _output_qubit_list=[circuit.qubits[i] for i in [2, 0, 1]],
    )
    restored = QCProgram.from_qiskit(circuit).to_qiskit()
    assert circuit.layout is not None
    assert restored.layout is not None
    assert restored.layout.initial_index_layout() == circuit.layout.initial_index_layout()
    assert restored.layout.final_index_layout() == circuit.layout.final_index_layout()
    np.testing.assert_allclose(Operator(restored).data, Operator(circuit).data)


def test_physical_qasm_layout_without_input_count() -> None:
    """Physical OpenQASM retains its layout and classical output order."""
    circuit = QuantumCircuit(5, 3)
    circuit.x(4)
    circuit.measure([4, 1], [2, 0])
    vars(circuit)["_layout"] = TranspileLayout(
        Layout.from_qubit_list(circuit.qubits),
        dict(zip(circuit.qubits, range(5), strict=True)),
    )
    restored = QCProgram.from_qiskit(circuit).to_qiskit()
    assert circuit.layout is not None
    assert restored.layout is not None
    assert restored.layout.initial_index_layout() == circuit.layout.initial_index_layout()
    assert restored.layout.final_index_layout() == list(range(5))
    assert sample(circuit, shots=8, seed=1) == sample(restored, shots=8, seed=1) == {"100": 8}


def test_transform_clears_layout() -> None:
    """Cleanup removes mapping metadata when qubit identity may change."""
    circuit = transpile(QuantumCircuit(2), initial_layout=[1, 0], optimization_level=0)
    program = QCProgram.from_qiskit(circuit).to_qco()
    program.cleanup()
    assert program.to_qiskit().layout is None


def test_transpiler_added_ancillas_and_routing_round_trip() -> None:
    """Keep actual transpiler output, including added ancillas and routing."""
    original = QuantumCircuit(3)
    original.h(0)
    original.cx(0, 2)
    original.cx(0, 1)
    circuit = transpile(
        original,
        coupling_map=[[0, 1], [1, 0], [1, 2], [2, 1], [2, 3], [3, 2]],
        initial_layout=[0, 1, 3],
        optimization_level=0,
        seed_transpiler=4,
    )
    assert circuit.layout is not None
    assert circuit.layout.final_layout is not None
    assert circuit.num_qubits > 3
    assert verify(original, circuit).verdict == VerificationVerdict.EQUIVALENT
    program = QCProgram.from_qiskit(circuit).to_qco().to_qc()
    restored = QCProgram.from_mlir_str(program.ir).to_qiskit()
    assert restored.layout is not None
    assert restored.layout.initial_index_layout() == circuit.layout.initial_index_layout()
    assert restored.layout.final_index_layout() == circuit.layout.final_index_layout()
    assert restored.layout.routing_permutation() == circuit.layout.routing_permutation()
    np.testing.assert_allclose(Operator(restored).data, Operator(circuit).data)
    np.testing.assert_allclose(Operator.from_circuit(restored).data, Operator.from_circuit(circuit).data)
    restored.x(restored.layout.final_index_layout()[0])
    assert verify(original, restored).verdict == VerificationVerdict.NOT_EQUIVALENT


@pytest.mark.parametrize("native", [False, True])
def test_attached_target_preserves_imported_qiskit_layout(*, native: bool) -> None:
    """Keep the imported permutation and drop phase for a target without gphase."""
    original = QuantumCircuit(2)
    original.x(0)
    original.h(1)
    circuit = transpile(original, initial_layout=[1, 0], optimization_level=0)
    circuit.global_phase = 0.25
    target = CompilerTarget(
        3,
        connectivity=CompilerTarget.Connectivity.all_to_all(),
        native_operations=CompilerTarget.NativeOperations([
            CompilerTarget.OperationCapability("x", 1, 0),
            CompilerTarget.OperationCapability("h", 1, 0),
        ]),
    )
    program = QCProgram.from_qiskit(circuit, native=native).to_qco()
    program.run_pass_pipeline(
        "builtin.module(canonicalize)", target_environment=_test_target_environment(target), preserve_layout=True
    )
    restored = program.to_qiskit()
    assert restored.layout is not None
    assert restored.layout.initial_index_layout(filter_ancillas=True) == [1, 0]
    width = 3 if native else 2
    assert restored.num_qubits == width
    expected = QuantumCircuit(width)
    expected.compose(original, inplace=True)
    np.testing.assert_allclose(Operator.from_circuit(restored).data, Operator(expected).data, atol=1e-12)


@pytest.mark.parametrize(
    ("routed", "basis", "disabled_site"),
    [(True, "u", True), (True, "fixed_rx", False), (False, "u", False), (False, "fixed_rx", True)],
)
def test_native_mapping_exports_full_qiskit_layout(*, routed: bool, basis: str, disabled_site: bool) -> None:
    """Qiskit recovers the logical wire order after placement and routing."""
    operations = (
        [CompilerTarget.OperationCapability("u", 1, 3), CompilerTarget.OperationCapability("cz", 2, 0)]
        if basis == "u"
        else [
            CompilerTarget.OperationCapability("rz", 1, 1),
            CompilerTarget.OperationCapability("rx", 1, 1, fixed_parameters=[np.pi / 2]),
            CompilerTarget.OperationCapability("cz", 2, 0),
        ]
    )
    target = CompilerTarget(
        [CompilerTarget.Site(site) for site in ([0, 2, 1, 4, 3] if disabled_site else [0, 2, 1, 4])],
        name="sparse line",
        connectivity=(
            CompilerTarget.Connectivity([(0, 2), (2, 1), (1, 4), *([(4, 3)] if disabled_site else [])])
            if routed
            else CompilerTarget.Connectivity.all_to_all()
        ),
        native_operations=CompilerTarget.NativeOperations([
            CompilerTarget.OperationCapability("measure", 1, 0, site_tuples=[[site] for site in [0, 2, 1, 4]]),
            *operations,
            CompilerTarget.OperationCapability("gphase", 0, 1),
        ]),
    )
    circuit = QuantumCircuit(3)
    circuit.h(0)
    circuit.rx(0.31, 1)
    circuit.cx(0, 2)
    circuit.rz(0.27, 2)
    circuit.cx(0, 1)
    circuit.cx(1, 2)  # A triangle cannot be placed on a line without routing.
    program = QCProgram.from_qiskit(circuit).to_qco()
    program.compile_for_target(_test_target_environment(target))
    exported = program.to_qiskit(target=target, copy=True)
    if basis == "fixed_rx":
        assert set(exported.count_ops()) <= {"rx", "rz", "cz"}
        assert all(gate.operation.params == [np.pi / 2] for gate in exported.data if gate.operation.name == "rx")
    payload = compile_program(
        circuit,
        target=TargetEnvironment(target, PayloadSpecification.from_program_format(ProgramFormat.QPY)),
        options=CompilationOptions(verify=True),
    )
    assert isinstance(payload, CompiledProgram)
    assert isinstance(payload.payload, bytes)
    restored = qpy.load(BytesIO(payload.payload))[0]
    assert restored.layout is not None
    assert sorted(restored.layout.initial_index_layout()) == list(range(5))
    assert sorted(restored.layout.final_index_layout(filter_ancillas=False)) == list(range(5))
    layout = exported.layout
    assert layout is not None
    assert sorted(layout.initial_index_layout()) == list(range(5))
    assert len(layout.routing_permutation()) == 5
    assert sorted(layout.final_index_layout(filter_ancillas=False)) == list(range(5))
    expected = QuantumCircuit(5)
    expected.compose(circuit, [0, 1, 2], inplace=True)
    np.testing.assert_allclose(Operator.from_circuit(restored).data, Operator(expected).data, atol=1e-12)
    np.testing.assert_allclose(Operator.from_circuit(exported).data, Operator(expected).data, atol=1e-12)
    qc = program.to_qc()
    np.testing.assert_allclose(
        Operator.from_circuit(qc.to_qiskit(target=target)).data,
        Operator(expected).data,
        atol=1e-12,
    )


@pytest.mark.parametrize("sites", [[0, 1], [1, 0], [1, 3]])
def test_native_layout_uses_recorded_physical_sites(sites: list[int]) -> None:
    """Physical layouts survive target reordering and omitted non-placeable sites."""
    target = CompilerTarget(
        [CompilerTarget.Site(site) for site in sites],
        name="site order",
        connectivity=CompilerTarget.Connectivity.all_to_all(),
        native_operations=CompilerTarget.NativeOperations.unrestricted(),
    )
    circuit = QuantumCircuit(2)
    circuit.x(0)
    circuit.h(1)
    program = QCProgram.from_qiskit(circuit).to_qco()
    program.compile_for_target(_test_target_environment(target))
    restored = QCProgram.from_mlir_str(program.to_qc().ir)
    expected = QuantumCircuit(max(sites) + 1)
    expected.compose(circuit, range(2), inplace=True)
    attached = restored.to_qiskit(copy=True)
    assert attached.layout is not None
    assert attached.num_qubits == max(sites) + 1
    np.testing.assert_allclose(Operator.from_circuit(attached).data, Operator(expected).data, atol=1e-12)

    reversed_target = CompilerTarget(
        list(reversed(target.sites)),
        name="reversed site order",
        connectivity=CompilerTarget.Connectivity.all_to_all(),
        native_operations=CompilerTarget.NativeOperations.unrestricted(),
    )
    reordered = restored.to_qiskit(target=reversed_target)
    assert reordered.layout is not None
    np.testing.assert_allclose(Operator.from_circuit(reordered).data, Operator(expected).data, atol=1e-12)


def test_native_compilation_composes_imported_qiskit_layout() -> None:
    """Compilation keeps the program qubits and output order of a Qiskit layout."""
    first = QuantumRegister(2, "a")
    second = QuantumRegister(1, "b")
    source = QuantumCircuit(first, [Qubit()], second)
    source.h(0)
    source.cx(0, 2)
    source.cx(3, 1)
    source.swap(1, 3)
    source.cx(1, 2)
    source.ry(0.3, 3)
    # Qiskit elides the SWAP, routes on a line, and adds an ancilla.
    circuit = transpile(
        source,
        coupling_map=[[0, 1], [1, 2], [2, 3], [3, 4]],
        initial_layout=[4, 0, 2, 1],
        optimization_level=2,
        seed_transpiler=1,
    )
    assert circuit.layout is not None
    assert circuit.layout.final_index_layout() != circuit.layout.initial_index_layout(filter_ancillas=True)
    assert len(circuit.layout.initial_index_layout(filter_ancillas=True)) < circuit.num_qubits
    target = CompilerTarget(
        circuit.num_qubits,
        connectivity=CompilerTarget.Connectivity.all_to_all(),
        native_operations=CompilerTarget.NativeOperations.unrestricted(),
    )
    environment = _test_target_environment(target)
    expected = Operator.from_circuit(circuit).data

    program = QCProgram.from_qiskit(circuit).to_qco()
    program.compile_for_target(environment)
    compiled = program.to_qc().to_qiskit(target=target)
    exported = compile_program(circuit, target=environment, output=OutputFormat.QISKIT)
    for result in (compiled, exported):
        assert result.layout is not None
        np.testing.assert_allclose(Operator.from_circuit(result).data, expected, atol=1e-10)


@pytest.mark.parametrize("ir_round_trip", [False, True])
def test_scalar_and_local_bit_source_names_are_optional(*, ir_round_trip: bool) -> None:
    """Export and execute scoped storage with or without cosmetic source names."""
    program = QCProgram.from_openqasm_str("""OPENQASM 3.1;
include "stdgates.inc";
qubit flag;
bit result;
for int i in [0:1] {
  bit syndrome;
  h flag;
  syndrome = measure flag;
  if (syndrome) { x flag; }
}
result = measure flag;
""")
    if ir_round_trip:
        program = QCProgram.from_mlir_str(program.ir)
    restored = program.to_qiskit(copy=True)
    assert restored.num_qubits == 1
    assert restored.num_clbits == 2
    assert restored.cregs[-1].name == "result"
    assert all(key.startswith("0") for key in sample(restored, shots=8, seed=1))
    emitted = program.to_openqasm3().source
    if not ir_round_trip:
        assert [register.name for register in restored.qregs] == ["flag"]
        assert "syndrome" in [register.name for register in restored.cregs]
        assert "qubit flag;" in emitted
    assert emitted.index("for ") < emitted.index("\n  bit ")
    assert "bit[1] result;" in emitted
    assert sample(emitted, shots=8, seed=1) == {"0": 8}


@pytest.mark.parametrize("local_name", ["syndrome", "flag"])
def test_local_source_name_does_not_steal_output_register_name(local_name: str) -> None:
    """A scoped debug label must yield to an explicitly named output register."""
    program = QCProgram.from_openqasm_str(
        """OPENQASM 3.1;
qubit flag;
bit syndrome;
for int i in [0:1] {
  bit LOCAL = 0;
}
syndrome = measure flag;
""".replace("LOCAL", local_name)
    )
    circuit = program.to_qiskit()
    assert [register.name for register in circuit.cregs] == ["_mqt_c0", "syndrome"]


@pytest.mark.parametrize("hint", ["same", "", "q", "result", "theta"])
def test_scalar_name_hints_yield_to_registers_and_parameters(hint: str) -> None:
    """Debug names must not reject valid IR or replace declared resource names."""
    source = QCProgram.from_openqasm_str("""OPENQASM 3.1;
include "stdgates.inc";
input float theta;
qubit a;
qubit b;
qubit[1] q;
bit[3] result;
rx(theta) a;
result[0] = measure a;
result[1] = measure b;
result[2] = measure q[0];
""")
    program = QCProgram.from_mlir_str(source.ir.replace("qc.alloc : !qc.qubit", f'qc.alloc : !qc.qubit loc("{hint}")'))
    circuit = program.to_qiskit(copy=True)
    names = [register.name for register in [*circuit.qregs, *circuit.cregs]]
    assert circuit.num_qubits == circuit.num_clbits == 3
    assert len(names) == len(set(names))
    assert all(names)
    assert "q" in [register.name for register in circuit.qregs]
    assert [register.name for register in circuit.cregs] == ["result"]
    assert "theta" not in names
    assert [parameter.name for parameter in circuit.parameters] == ["theta"]
    emitted = program.to_openqasm3().source
    assert "qubit[1] q;" in emitted
    assert "bit[3] result;" in emitted
    assert QCProgram.from_openqasm_str(emitted).to_qiskit().num_qubits == 3


def test_empty_local_bit_name_hint_falls_back_to_generated_name() -> None:
    """An empty debug location is not a classical register declaration name."""
    source = QCProgram.from_openqasm_str("""OPENQASM 3.1;
qubit flag;
bit result;
for int i in [0:1] {
  bit scratch = 0;
}
result = measure flag;
""")
    ir = "\n".join(
        line + ' loc("")' if "cbit.alloc" in line and "mqt.register_name" not in line else line
        for line in source.ir.splitlines()
    )
    circuit = QCProgram.from_mlir_str(ir).to_qiskit()
    assert len(circuit.cregs) == 2
    assert all(register.name for register in circuit.cregs)
    assert circuit.cregs[-1].name == "result"


@pytest.mark.parametrize(
    ("size", "name", "error"),
    [(0, "empty", "does not support empty quantum registers"), (1, r"\FF", "register names must be UTF-8")],
)
def test_invalid_named_qubit_register_export_is_rejected(size: int, name: str, error: str) -> None:
    """Reject invalid registers before entering native Qiskit constructors."""
    program = _single_qubit_program([
        f'%reg = memref.alloc() {{mqt.register_name = "{name}"}} : memref<{size}x!qc.qubit>',
        f"memref.dealloc %reg : memref<{size}x!qc.qubit>",
    ])
    with pytest.raises(RuntimeError, match=error):
        program.to_qiskit()


def test_export_loaded_qubit_references() -> None:
    """Keep the wire index through nested references and a named view."""
    program = QCProgram.from_mlir_str("""module {
  func.func @main() attributes {mqt.entry_point} {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %wires = memref.alloc() : memref<2x!qc.qubit>
    %refs = memref.alloca() : memref<1x!qc.qubit>
    %view = memref.alloca() {mqt.register_name = "selected"} : memref<1x!qc.qubit>
    %wire = memref.load %wires[%c1] : memref<2x!qc.qubit>
    memref.store %wire, %refs[%c0] : memref<1x!qc.qubit>
    %ref = memref.load %refs[%c0] : memref<1x!qc.qubit>
    memref.store %ref, %view[%c0] : memref<1x!qc.qubit>
    %selected = memref.load %view[%c0] : memref<1x!qc.qubit>
    qc.x %selected : !qc.qubit
    memref.dealloc %wires : memref<2x!qc.qubit>
    return
  }
}""")
    circuit = program.to_qiskit()
    (gate,) = circuit.data
    assert gate.operation.name == "x"
    bit = circuit.find_bit(gate.qubits[0])
    assert bit.index == 1
    assert [(reg.name, index) for reg, index in bit.registers] == [("selected", 0)]


@pytest.mark.parametrize(("slots", "error"), [((1, 0), "consecutive qubits"), ((0, 1), "must not overlap")])
def test_qiskit_named_physical_registers(slots: tuple[int, int], error: str) -> None:
    """Keep contiguous named wires when the physical target is attached."""
    target = CompilerTarget(
        3,
        connectivity=CompilerTarget.Connectivity.all_to_all(),
        native_operations=CompilerTarget.NativeOperations.unrestricted(),
    )
    program = QCProgram.from_mlir_str(f"""module {{
  func.func @main() attributes {{mqt.entry_point}} {{
    %q0 = qc.static 0 : !qc.qubit
    %q1 = qc.static 1 : !qc.qubit
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %reg = memref.alloca() {{mqt.register_name = "pair"}} : memref<2x!qc.qubit>
    memref.store %q{slots[0]}, %reg[%c0] : memref<2x!qc.qubit>
    memref.store %q{slots[1]}, %reg[%c1] : memref<2x!qc.qubit>
    %selected = memref.load %reg[%c0] : memref<2x!qc.qubit>
    qc.x %selected : !qc.qubit
    return
  }}
}}""")
    with pytest.raises(RuntimeError, match=error):
        program.to_qiskit(target=target, copy=True)
    if slots == (0, 1):
        native = program.to_qco()
        native.run_pass_pipeline("builtin.module()", target_environment=_test_target_environment(target))
        circuit = native.to_qiskit()
        assert circuit.num_qubits == 3
        (gate,) = circuit.data
        bit = circuit.find_bit(gate.qubits[0])
        assert bit.index == 0
        assert [(reg.name, index) for reg, index in bit.registers] == [("pair", 0)]


@pytest.mark.parametrize("native", [False, True])
def test_qiskit_nested_switch_captures_noncontiguous_block_bits(*, native: bool) -> None:
    """Block-local register membership need not partition its captured operands."""
    selector = ClassicalRegister(2, "selector")
    output = ClassicalRegister(2, "output")
    circuit = QuantumCircuit(QuantumRegister(4, "q"), selector, output)
    circuit.x(1)
    circuit.measure([0, 1], selector)
    with circuit.for_loop(range(1)), circuit.switch(selector) as case:
        with case(0, 2):
            circuit.x(2)
            circuit.measure(2, selector[0])
        with case(1):
            circuit.x(3)
            circuit.reset(0)
            circuit.measure(0, selector[0])
        with case(case.DEFAULT):
            circuit.x(2)
            circuit.x(3)
    circuit.measure([2, 3], output)
    source = QCProgram.from_qiskit(circuit, native=native).to_openqasm3().source
    assert sample(source, shots=8) == {"0111": 8}


def test_native_openqasm_preserves_physical_sites_and_phase() -> None:
    """Native export preserves idle-site holes and exact gate/global phases."""
    circuit = QuantumCircuit(4, global_phase=0.37)
    circuit.h(0)
    circuit.u(0.2, 0.3, 0.4, 2)
    circuit.cx(2, 0)
    circuit.sxdg(3)
    source = QCProgram.from_qiskit(circuit, native=True).to_openqasm3().source
    assert "cx $2, $0;" in source
    assert "inv @ sx $3;" in source
    np.testing.assert_allclose(simulate(source), Statevector(circuit).data, atol=1e-12)


def test_opaque_qpy_requires_target() -> None:
    """An opaque OpenQASM gate needs a target to resolve its QPY representation."""
    source = "OPENQASM 2.0; opaque hop a,b; qreg q[2]; hop q[1], q[0];"
    with pytest.raises(RuntimeError, match="requires a target that defines the gate"):
        compile_program(source, output=OutputFormat.QPY)

    target = CompilerTarget.for_gate_set(
        CompilerTarget.NativeOperations([
            CompilerTarget.OperationCapability("u", 1, 3),
            CompilerTarget.OperationCapability("cx", 2, 0),
            CompilerTarget.OperationCapability("hop", 2, 0),
        ])
    )
    (restored,) = qpy.load(BytesIO(compile_program(source, target=target, output=OutputFormat.QPY)))
    (call,) = restored.data
    assert call.operation.name == "hop"
    assert [restored.find_bit(q).index for q in call.qubits] == [1, 0]


def test_qiskit_native_opaque_gate_has_no_invented_definition() -> None:
    """Receiver-defined gates retain their parameters and ordered physical sites."""
    circuit = QuantumCircuit(4)
    circuit.append(Gate("hop", 2, [0.125]), [3, 1])
    with pytest.raises(RuntimeError, match="no circuit definition"):
        QCProgram.from_qiskit(circuit)
    program = QCProgram.from_qiskit(circuit, native=True)
    assert "func.func private" in program.ir
    with pytest.raises(RuntimeError, match="Opaque native calls require QPY"):
        program.to_qiskit(copy=True)
    with pytest.raises(ValueError, match="callee must have a body"):
        sample(program.copy(), shots=1)
    source = program.to_openqasm3().source
    assert "hop(0.125) $3, $1;" in source
    assert "gate hop" not in source
    with pytest.raises(RuntimeError):
        sample(source, shots=1)
    target = CompilerTarget(
        4,
        connectivity=CompilerTarget.Connectivity.all_to_all(),
        native_operations=CompilerTarget.NativeOperations([
            CompilerTarget.OperationCapability("hop", 2, 1, [[3, 1]], canonical_name="device_hop"),
            CompilerTarget.OperationCapability("other_hop", 2, 1, [[3, 1]], canonical_name="hop"),
        ]),
    )
    environment = TargetEnvironment(target, PayloadSpecification.from_program_format(ProgramFormat.QASM3))
    payload = serialize_program(circuit, target=environment).payload
    assert isinstance(payload, str)
    assert "hop(0.125) $3, $1;" in payload.splitlines()


@pytest.mark.parametrize(
    "gate",
    [library.XGate(), library.UGate(Parameter("z"), Parameter("a"), Parameter("m")), library.CRXGate(0.37)],
    ids=["fixed", "symbolic", "controlled"],
)
def test_target_gate_alias_survives_qpy(gate: Gate) -> None:
    """Native aliases retain names, parameter order, wires, and exact phases."""
    name = f"device_{gate.name}"
    target = CompilerTarget(
        2,
        connectivity=CompilerTarget.Connectivity.all_to_all(),
        native_operations=CompilerTarget.NativeOperations([
            CompilerTarget.OperationCapability(name, gate.num_qubits, len(gate.params), canonical_name=gate.name),
            CompilerTarget.OperationCapability("gphase", 0, 1),
        ]),
    )
    source = QuantumCircuit(2, global_phase=0.29)
    source.append(gate, [1, 0][: gate.num_qubits])
    exported = QCProgram.from_qiskit(source, native=True).to_qiskit(target=target)
    environment = TargetEnvironment(target, PayloadSpecification.from_program_format(ProgramFormat.QPY))
    payload = serialize_program(exported, target=environment).payload
    assert isinstance(payload, bytes)
    (restored,) = qpy.load(BytesIO(payload))
    assert restored.count_ops() == {name: 1}
    assert restored.data[0].operation.params == gate.params
    bindings = dict(zip(source.parameters, [0.17, -0.31, 0.53], strict=False))
    np.testing.assert_allclose(
        Operator(restored.assign_parameters(bindings)).data,
        Operator(source.assign_parameters(bindings)).data,
        atol=1e-12,
    )


def test_symbolic_gate_aliases_own_their_parameters() -> None:
    """Mutating an exported alias leaves other occurrences and the input intact."""
    theta = Parameter("theta")
    source = QuantumCircuit(2)
    source.u(theta, 0, 0, 0)
    source.u(theta, 0, 0, 1)
    target = CompilerTarget(
        2,
        connectivity=CompilerTarget.Connectivity.all_to_all(),
        native_operations=CompilerTarget.NativeOperations([
            CompilerTarget.OperationCapability("device_u", 1, 3, canonical_name="u"),
        ]),
    )
    exported = QCProgram.from_qiskit(source, native=True).to_qiskit(target=target)
    first, second = (item.operation for item in exported.data)
    first.params[0] = 0.25
    first.definition.data[0].operation.params[0] = 0.5
    assert second.params[0] == theta
    assert second.definition.data[0].operation.params[0] == theta
    assert source.data[0].operation.params[0] == theta


@pytest.mark.parametrize("name", ["bad;gate", "if"])
def test_qiskit_native_export_rejects_invalid_gate_names(name: str) -> None:
    """Opaque names cannot introduce OpenQASM syntax or keywords."""
    circuit = QuantumCircuit(1)
    circuit.append(Gate(name, 1, []), [0])
    with pytest.raises(RuntimeError, match="external gate name"):
        QCProgram.from_qiskit(circuit, native=True).to_openqasm3()


@pytest.mark.parametrize(
    "operation",
    [AnnotatedOperation(library.SGate(), InverseModifier()), Instruction("custom", 1, 0, [])],
)
def test_qiskit_native_import_rejects_unlowered_operations(operation: Instruction | AnnotatedOperation) -> None:
    """Native import rejects instructions and modifiers before reading definitions."""
    circuit = QuantumCircuit(1)
    circuit.append(operation, [0])
    with pytest.raises(RuntimeError, match="Native import requires concrete gates"):
        QCProgram.from_qiskit(circuit, native=True)


def test_qiskit_opaque_gate_rejects_conflicting_signatures() -> None:
    """OpenQASM cannot overload one gate name with different arities."""
    circuit = QuantumCircuit(2)
    circuit.append(Gate("hop", 1, []), [0])
    circuit.append(Gate("hop", 2, []), [0, 1])
    with pytest.raises(RuntimeError, match="conflicting signatures"):
        QCProgram.from_qiskit(circuit, native=True)


def test_qiskit_opaque_gate_inside_while_loop() -> None:
    """Opaque gates in loop bodies declare their callee in the enclosing module."""
    circuit = QuantumCircuit(2, 1)
    circuit.measure(0, 0)
    with circuit.while_loop((circuit.clbits[0], 1)):
        circuit.append(Gate("hop", 1, []), [1])
        circuit.measure(0, 0)
    text = str(QCProgram.from_qiskit(circuit, native=True))
    assert "func.func private @opaque(!qc.qubit)" in text
    assert "scf.while" in text


@pytest.mark.parametrize("width", [0, 1])
def test_native_import_never_reads_gate_definitions(width: int) -> None:
    """Opaque gates use their signature; unsupported zero-qubit calls fail first."""
    reads = 0

    class DeviceGate(Gate):
        @property
        @override
        def definition(self) -> QuantumCircuit:
            nonlocal reads
            reads += 1
            msg = "device gate has no definition"
            raise ValueError(msg)

        @definition.setter
        @override
        def definition(self, value: object) -> None:
            pass

    circuit = QuantumCircuit(1)
    gate = DeviceGate("device_gate", width, [])
    circuit.append(gate, range(width))
    if width == 0:
        with pytest.raises(RuntimeError, match="Opaque gates must act on device qubits"):
            QCProgram.from_qiskit(circuit, native=True)
    else:
        assert "device_gate $0;" in QCProgram.from_qiskit(circuit, native=True).to_openqasm3().source
        circuit.append(AnnotatedOperation(gate, InverseModifier()), [0])
        with pytest.raises(RuntimeError, match="Native import requires concrete gates"):
            QCProgram.from_qiskit(circuit, native=True)
    assert reads == 0
    with pytest.raises(RuntimeError, match="does not expose a circuit definition"):
        QCProgram.from_qiskit(circuit)
    assert reads == 1


def test_native_import_bounds_control_flow_expansion() -> None:
    """Only irregular lists expand each iteration into a separate body."""

    def nested(values: list[int]) -> QuantumCircuit:
        body = QuantumCircuit(1)
        body.x(0)
        for _ in range(4):
            outer = QuantumCircuit(1)
            outer.for_loop(values, None, body, [0], [])
            body = outer
        return body

    assert QCProgram.from_qiskit(nested(list(range(40))), native=True).is_valid
    with pytest.raises(RuntimeError, match="instruction expansion exceeds"):
        QCProgram.from_qiskit(nested([0, 2, *range(3, 41)]), native=True)


def test_preserve_unitary_before_readout() -> None:
    """Standalone synthesis and opt-in compilation preserve coherent reuse."""
    target = Target(num_qubits=2)
    target.add_instruction(library.RGate(Parameter("theta"), Parameter("phi")))
    target.add_instruction(library.CZGate())
    target.add_instruction(Measure())
    circuit = QuantumCircuit(2, 2)
    circuit.h(0)
    circuit.h(1)
    circuit.cz(0, 1)
    circuit.rz(0.37, 1)
    circuit.measure(range(2), range(2))

    compiled = compile_program(circuit, target=target)
    assert isinstance(compiled, QuantumCircuit)
    assert "cz" not in compiled.count_ops()

    preserved = compile_program(circuit, target=target, options=CompilationOptions(preserve_unitary=True))
    assert isinstance(preserved, QuantumCircuit)
    program = QCProgram.from_qiskit(circuit).to_qco()
    environment = TargetEnvironment.from_qiskit(target)
    program.synthesize_for_target(environment)
    circuit.remove_final_measurements()
    for result in (preserved, program.to_qiskit(target=environment.target)):
        result.remove_final_measurements()
        assert Operator.from_circuit(result).equiv(Operator(circuit))


def test_qiskit_target_retains_disabled_site_holes_and_source_header() -> None:
    """Keep physical addresses and local metadata through explicit compilation."""
    sites = (0, 1, 3, 4)
    target = Target(num_qubits=5)
    target.add_instruction(Barrier(5))
    target.add_instruction(library.RZGate(Parameter("theta")), {(site,): None for site in sites})
    target.add_instruction(library.SXGate(), {(site,): None for site in sites})
    target.add_instruction(library.CZGate(), dict.fromkeys(((0, 1), (1, 0), (1, 3), (3, 1), (3, 4), (4, 3))))
    target.add_instruction(Measure(), {(site,): None for site in sites})
    compiler_target = CompilerTarget.from_qiskit(target)
    assert [site.id for site in compiler_target.sites] == list(sites)
    circuit = QuantumCircuit(4, 4, name="source-header", metadata={"nested": [1]})
    circuit.x(3)
    circuit.cx(3, 0)
    circuit.measure(range(4), range(4))

    compiled = compile_program(circuit, target=target)

    assert isinstance(compiled, QuantumCircuit)
    assert compiled.num_qubits == 5
    assert all(compiled.find_bit(qubit).index in sites for item in compiled.data for qubit in item.qubits)
    assert compiled.layout is not None
    assert sorted(compiled.layout.initial_index_layout()) == list(range(5))
    assert sample(compiled, shots=8) == {"1001": 8}
    logical = circuit.copy()
    logical.remove_final_measurements()
    physical = compiled.copy()
    physical.remove_final_measurements()
    expected = QuantumCircuit(5)
    expected.compose(logical, range(4), inplace=True)
    reference = Operator(expected).data
    # Only the unmeasured circuit must preserve output phases.
    unitary = compile_program(logical, target=target)
    assert isinstance(unitary, QuantumCircuit)
    np.testing.assert_allclose(Operator.from_circuit(unitary).data, reference, atol=1e-12)
    np.testing.assert_allclose(np.abs(Operator.from_circuit(physical).data), np.abs(reference), atol=1e-12)
    assert compiled.name == circuit.name
    assert compiled.metadata == circuit.metadata
    compiled.metadata["nested"].append(2)
    assert circuit.metadata == {"nested": [1]}
    artifact = serialize_program(
        compiled,
        target=TargetEnvironment(compiler_target, PayloadSpecification.from_program_format(ProgramFormat.QASM3)),
    )
    payload = artifact.payload
    assert isinstance(payload, str)
    raw_counts = sample(payload, shots=8)
    assert artifact.result_layout is not None
    counts = {artifact.result_layout.decode_bits(bits): count for bits, count in raw_counts.items()}
    assert counts == {"1001": 8}


@pytest.mark.parametrize("rotation", ["rx", "prx"])
def test_compiler_target_qiskit_output_preserves_physical_sites(rotation: str) -> None:
    """Explicit compiler targets retain native addresses for later serialization."""
    target = CompilerTarget(
        [CompilerTarget.Site(site) for site in (1, 2, 5)],
        name="sparse native target",
        connectivity=CompilerTarget.Connectivity.all_to_all(),
        native_operations=CompilerTarget.NativeOperations([
            CompilerTarget.OperationCapability(rotation, 1, 1 if rotation == "rx" else 2),
            CompilerTarget.OperationCapability("rz", 1, 1),
            CompilerTarget.OperationCapability("cz", 2, 0),
            CompilerTarget.OperationCapability("measure", 1, 0),
        ]),
    )
    circuit = QuantumCircuit(2)
    circuit.rx(1.0, 0)
    circuit.cz(0, 1)
    circuit.measure_all()
    native = compile_program(
        circuit, target=target, options=CompilationOptions(seed=7, mapping=MappingOptions(trials=1))
    )
    assert native.num_qubits == 6
    assert native.layout is not None
    artifact = serialize_program(
        native, target=TargetEnvironment(target, PayloadSpecification(PayloadFormat("openqasm", "3.0")))
    )
    assert isinstance(artifact.payload, str)
    parameters = "1.0" if rotation == "rx" else "1.0, 0.0"
    assert f"{rotation}({parameters}) $1;" in artifact.payload
    assert "cz $1, $2;" in artifact.payload
    assert "c[0] = measure $1;" in artifact.payload
    assert "c[1] = measure $2;" in artifact.payload


def test_newer_qiskit_warns_once() -> None:
    """Newer native interfaces warn once even when warnings are always enabled."""
    script = """
import importlib
import warnings
import qiskit
from mqt.core import UntestedVersionWarning
from mqt.core.mlir import QCProgram
capi = importlib.import_module('qiskit._accelerate.capi')
capi.API_VERSION = 0x026300F0
qiskit.__version__ = '2.99.0'
with warnings.catch_warnings(record=True) as seen:
    warnings.simplefilter('always', UntestedVersionWarning)
    for _ in range(2):
        try:
            QCProgram.from_qiskit(qiskit.QuantumCircuit(1))
        except RuntimeError:
            pass  # The real capsule deliberately retains its installed ABI.
assert len(seen) == 1, seen
assert seen[0].category is UntestedVersionWarning
assert '2.99.0' in str(seen[0].message)
"""
    subprocess.run([sys.executable, "-c", script], check=True)  # ruff:ignore[subprocess-without-shell-equals-true] Fixed script in an isolated interpreter.


def test_qpy_compilation_and_native_readout() -> None:
    """QPY preserves dynamic control flow and native logical readout."""
    circuit = QuantumCircuit(2, 2)
    circuit.x(0)
    circuit.measure(0, 0)
    with circuit.if_test((circuit.clbits[0], True)):
        circuit.x(1)
    circuit.measure(1, 1)
    payload = compile_program(circuit, output=OutputFormat.QPY)
    assert isinstance(payload, bytes)
    assert qpy.get_qpy_version(BytesIO(payload)) == 17
    restored = qpy.load(BytesIO(payload))[0]
    assert restored.count_ops() == circuit.count_ops()
    assert sample(QCProgram.from_qiskit(restored), shots=1) == {"11": 1}

    target = CompilerTarget(
        2,
        connectivity=CompilerTarget.Connectivity.all_to_all(),
        native_operations=CompilerTarget.NativeOperations([
            CompilerTarget.OperationCapability("x", 1, 0),
            CompilerTarget.OperationCapability("measure", 1, 0),
        ]),
    )
    environment = TargetEnvironment(target, PayloadSpecification.from_program_format(ProgramFormat.QPY))
    native = QuantumCircuit(2, 3)
    native.metadata = {"labels": ["original"]}
    native.x(0)
    native.measure([0, 1], [2, 0])
    program = serialize_program(native, target=environment)
    assert program.program_format == ProgramFormat.QPY
    assert program.result_width == 3
    assert program.result_layout is not None
    assert program.result_layout.decode_bits("01") == "100"
    assert isinstance(program.payload, bytes)
    restored = qpy.load(BytesIO(program.payload))[0]
    assert restored.count_ops() == {"x": 1, "measure": 2}


@pytest.mark.parametrize(
    ("body", "expected"),
    [
        ("x $0; measure $0; reset $0;", ""),
        ("bit c; x $0; measure $0; reset $0; c = measure $0;", "0"),
        ("bit[2] c; x $0; measure $0; reset $0; c[0] = measure $0; x $0; c[1] = measure $0;", "10"),
    ],
)
def test_qpy_readout_omits_temporary_measurements(body: str, expected: str) -> None:
    """Decode only the declared output when an earlier measurement needs storage."""
    target = CompilerTarget.from_device(open_ddsim_device(1))
    environment = TargetEnvironment(target, PayloadSpecification.from_program_format(ProgramFormat.QPY))
    source = QCProgram.from_openqasm_str(f'OPENQASM 3; include "stdgates.inc"; {body}')
    program = serialize_program(source, target=environment)
    assert isinstance(program.payload, bytes)
    restored = qpy.load(BytesIO(program.payload))[0]
    counts = sample(restored, shots=1)
    assert counts == {expected + "1": 1}
    assert program.result_width == len(expected)
    assert decode_counts(counts, program.result_width, 1, program.result_layout) == {expected: 1}
    assert decode_shots(list(counts), program.result_width, 1, program.result_layout) == [expected]


@pytest.mark.parametrize("program_format", [ProgramFormat.QASM3, ProgramFormat.QPY])
@pytest.mark.parametrize("native", [False, True])
def test_zero_readout_retains_known_classical_outputs(program_format: ProgramFormat, *, native: bool) -> None:
    """Measurement-free programs retain their outputs without a result layout."""
    circuit = QuantumCircuit(1, 2)
    circuit.x(0)
    target = CompilerTarget.from_device(open_ddsim_device(1))
    environment = TargetEnvironment(target, PayloadSpecification.from_program_format(program_format))
    program = serialize_program(circuit, target=environment) if native else compile_program(circuit, target=environment)
    assert isinstance(program, CompiledProgram)
    assert program.result_width == 2
    assert program.result_layout is None
    if program_format == ProgramFormat.QPY:
        assert isinstance(program.payload, bytes)
        restored = qpy.load(BytesIO(program.payload))[0]
        assert restored.num_clbits == 2
        assert restored.count_ops() == {"x": 1}
    else:
        assert isinstance(program.payload, str)
        assert "bit[0]" not in program.payload
        assert "measure" not in program.payload


def test_compiled_loose_classical_bits_remain_available_to_native_clients() -> None:
    """Native payloads retain bits that cannot form partitioned Qiskit headers."""
    circuit = QuantumCircuit(1)
    circuit.add_bits([Clbit()])
    circuit.measure(0, 0)
    program = compile_program(circuit, target=open_ddsim_device(1))
    assert program.result_width == 1
    assert sample(program.payload, shots=1) == {"0": 1}


@pytest.mark.parametrize(
    ("version", "supported"),
    [
        ("not installed", False),
        (None, False),
        ("2.5.0rc1", False),
        ("2.5.0", True),
        ("2.7.0.dev1", True),
        ("3.0.0", False),
        ("unknown", False),
        ("2.6.0garbage", False),
    ],
)
def test_qpy_hook_requires_supported_qiskit(version: str | None, *, supported: bool) -> None:
    """Unsupported installed versions leave non-Qiskit payload formats available."""
    script = f"""
import importlib.metadata
import sys
original = importlib.metadata.version
lookups = []
def installed(name):
    if name != 'qiskit':
        return original(name)
    lookups.append(name)
    if {version!r} == 'not installed':
        raise importlib.metadata.PackageNotFoundError(name)
    return {version!r}
importlib.metadata.version = installed
from mqt.core.mlir import CompilerTarget, PayloadSpecification, QCProgram, TargetEnvironment, serialize_program
from mqt.core.qdmi import ProgramFormat, open_ddsim_device
assert 'qiskit' not in sys.modules
TargetEnvironment.from_device(open_ddsim_device(1), program_format=ProgramFormat.QASM3)
assert not lookups
payload = PayloadSpecification.from_program_format(ProgramFormat.QPY)
target = CompilerTarget(
    1, connectivity=CompilerTarget.Connectivity.all_to_all(),
    native_operations=CompilerTarget.NativeOperations([
        CompilerTarget.OperationCapability("x", 1, 0),
    ]),
)
try:
    serialize_program(QCProgram.from_openqasm_str("OPENQASM 3; x $0;"),
                      target=TargetEnvironment(target, payload))
except RuntimeError:
    assert not {supported!r}
else:
    assert {supported!r}
PayloadSpecification.from_program_format(ProgramFormat.QASM3)
"""
    subprocess.run([sys.executable, "-c", script], check=True)  # ruff:ignore[subprocess-without-shell-equals-true] Isolate module initialization.


def test_measurement_free_source_submission() -> None:
    """Initialized classical outputs do not require an explicit result layout."""
    circuit = QuantumCircuit(1, 1)
    circuit.x(0)
    job = submit_program(circuit, target=open_ddsim_device(1), num_shots=3)
    assert job.wait()
    assert job.get_shots() == ["0"] * 3


@pytest.mark.parametrize("program_format", [ProgramFormat.QPY, ProgramFormat.QASM3, ProgramFormat.QASM2])
def test_serialize_native_delays(program_format: ProgramFormat) -> None:
    """Retain the duration, placement, and order of scheduled native instructions."""
    target = CompilerTarget(
        [CompilerTarget.Site(0), CompilerTarget.Site(1)],
        name="timed",
        connectivity=CompilerTarget.Connectivity.all_to_all(),
        native_operations=CompilerTarget.NativeOperations([
            CompilerTarget.OperationCapability("delay", 1, 1, site_tuples=[[1]]),
            CompilerTarget.OperationCapability("measure", 1, 0, site_tuples=[[0], [1]]),
        ]),
    )
    environment = TargetEnvironment(target, PayloadSpecification.from_program_format(program_format))
    circuit = QuantumCircuit(2, 2)
    ticks = 2**53 + 1
    circuit.delay(ticks, 1)
    circuit.measure(1, 0)
    circuit.delay(3250, 1, unit="ps")
    circuit.measure(0, 1)
    if program_format == ProgramFormat.QASM2:
        with pytest.raises((RuntimeError, ValueError), match="delay requires OpenQASM 3"):
            serialize_program(circuit, target=environment)
        return
    program = serialize_program(circuit, target=environment)
    if program_format == ProgramFormat.QPY:
        assert isinstance(program.payload, bytes)
        (restored,) = qpy.load(BytesIO(program.payload))
        assert [(item.name, restored.find_bit(item.qubits[0]).index) for item in restored] == [
            ("delay", 1),
            ("measure", 1),
            ("delay", 1),
            ("measure", 0),
        ]
        assert restored.data[0].operation.duration == ticks
        assert restored.data[0].operation.unit == "dt"
        assert restored.data[2].operation.duration == expr.lift(Duration.ps(3250))
    else:
        assert isinstance(program.payload, str)
        assert f"delay[{ticks}dt] $1;\nc[0] = measure $1;\ndelay[3.25ns] $1;\nc[1] = measure $0;" in program.payload
        restored = QCProgram.from_openqasm_str(program.payload).to_qco().to_qiskit()
        delays = [item.operation.duration for item in restored if item.name == "delay"]
        assert delays == [ticks, expr.lift(Duration.ns(3.25))]
    assert program.result_width == 2
    assert program.result_layout is None
    circuit.delay(1, 0)
    with pytest.raises(ValueError, match="cannot be emitted as native"):
        serialize_program(circuit, target=environment)


@pytest.mark.parametrize("program_format", [ProgramFormat.QPY, ProgramFormat.QASM3])
def test_serialization_rejects_unsupported_native_placement(program_format: ProgramFormat) -> None:
    """Native exporters enforce the ordered sites of a controlled gate."""
    target = CompilerTarget(
        [CompilerTarget.Site(0), CompilerTarget.Site(1)],
        name="directed",
        connectivity=CompilerTarget.Connectivity.all_to_all(),
        native_operations=CompilerTarget.NativeOperations([
            CompilerTarget.OperationCapability("cx", 2, 0, site_tuples=[[0, 1]])
        ]),
    )
    environment = TargetEnvironment(target, PayloadSpecification.from_program_format(program_format))
    forward = QuantumCircuit(2)
    forward.cx(0, 1)
    assert serialize_program(forward, target=environment).payload
    reverse = QuantumCircuit(2)
    reverse.cx(1, 0)
    with pytest.raises(ValueError, match="cannot be emitted as native"):
        serialize_program(reverse, target=environment)


def test_qpy_serialization_requires_physical_site_ids() -> None:
    """Require placement on the target and write the placed wire to QPY."""
    target = CompilerTarget(
        [CompilerTarget.Site(5, "q5")],
        name="sparse",
        connectivity=CompilerTarget.Connectivity.all_to_all(),
        native_operations=CompilerTarget.NativeOperations.unrestricted(),
    )
    environment = TargetEnvironment(target, PayloadSpecification.from_program_format(ProgramFormat.QPY))
    missing_site = QuantumCircuit(6)
    missing_site.x(1)
    with pytest.raises(ValueError, match="target does not contain physical site 1"):
        serialize_program(missing_site, target=environment)

    program = QCProgram.from_openqasm_str('OPENQASM 3; include "stdgates.inc"; qubit q; x q;')
    with pytest.raises(ValueError, match="requires statically mapped qubits"):
        serialize_program(program, target=environment)

    payload = compile_program(program, target=environment, output=OutputFormat.QPY)
    (restored,) = qpy.load(BytesIO(payload))
    (gate,) = restored.data
    assert gate.operation.name == "x"
    assert restored.find_bit(gate.qubits[0]).index == 5


def test_native_program_requires_known_physical_sites() -> None:
    """Check physical wire addresses when submitting a prebuilt QC program."""
    circuit = QuantumCircuit(3)
    circuit.barrier(2)
    program = QCProgram.from_qiskit(circuit, native=True)
    with pytest.raises(ValueError, match="target does not contain physical site 2"):
        serialize_program(program, target=open_ddsim_device(2))


@pytest.mark.parametrize("instruction", ["measure", "reset"])
def test_qpy_serialization_checks_qc_readout_and_reset(instruction: str) -> None:
    """Apply device placement rules when native QC reaches QPY directly."""
    target = CompilerTarget(
        2,
        connectivity=CompilerTarget.Connectivity.all_to_all(),
        native_operations=CompilerTarget.NativeOperations([
            CompilerTarget.OperationCapability("x", 1, 0),
            CompilerTarget.OperationCapability("measure", 1, 0, site_tuples=[[0]]),
            CompilerTarget.OperationCapability("reset", 1, 0, site_tuples=[[0]]),
        ]),
    )
    circuit = QuantumCircuit(2, 1)
    circuit.x(1)
    if instruction == "measure":
        circuit.measure(1, 0)
    else:
        circuit.reset(1)
    program = QCProgram.from_qiskit(circuit, native=True)
    environment = TargetEnvironment(target, PayloadSpecification.from_program_format(ProgramFormat.QPY))
    with pytest.raises(ValueError, match=f"cannot be emitted as native Qiskit {instruction}"):
        serialize_program(program, target=environment)
    inspected = program.to_qiskit(target=target)
    assert inspected.data[-1].operation.name == instruction
    assert inspected.find_bit(inspected.data[-1].qubits[0]).index == 1


@pytest.mark.parametrize("supports_phase", [False, True])
def test_qpy_serialization_preserves_or_drops_both_global_phase_forms(*, supports_phase: bool) -> None:
    """Keep the relative CU phase under either payload policy for global phase."""
    operations = [CompilerTarget.OperationCapability("cu", 2, 4)]
    if supports_phase:
        operations.append(CompilerTarget.OperationCapability("gphase", 0, 1))
    target = CompilerTarget(
        2,
        connectivity=CompilerTarget.Connectivity.all_to_all(),
        native_operations=CompilerTarget.NativeOperations(operations),
    )
    environment = TargetEnvironment(target, PayloadSpecification.from_program_format(ProgramFormat.QPY))
    circuit = QuantumCircuit(2, global_phase=0.25)
    circuit.append(library.GlobalPhaseGate(0.5), [])
    circuit.cu(0.37, -0.21, 0.63, 0.42, 1, 0)
    program = serialize_program(circuit, target=environment)
    assert isinstance(program.payload, bytes)
    (restored,) = qpy.load(BytesIO(program.payload))
    expected = QuantumCircuit(2, global_phase=0.75 if supports_phase else 0)
    expected.cu(0.37, -0.21, 0.63, 0.42, 1, 0)
    np.testing.assert_allclose(Operator(restored).data, Operator(expected).data, atol=1e-12)


@pytest.mark.parametrize("controls", [1, 2, 4])
def test_qpy_serialization_accepts_variadic_native_controls(controls: int) -> None:
    """Variadic X capabilities support the corresponding controlled gates."""
    target = CompilerTarget(
        controls + 1,
        connectivity=CompilerTarget.Connectivity.all_to_all(),
        native_operations=CompilerTarget.NativeOperations([
            CompilerTarget.OperationCapability("x", CompilerTarget.OperationArity.variadic(1), 0)
        ]),
    )
    circuit = QuantumCircuit(controls + 1)
    circuit.mcx(list(range(controls)), controls)
    program = serialize_program(
        circuit, target=TargetEnvironment(target, PayloadSpecification.from_program_format(ProgramFormat.QPY))
    )
    assert isinstance(program.payload, bytes)
    restored = qpy.load(BytesIO(program.payload))[0]
    np.testing.assert_allclose(Operator(restored).data, Operator(circuit).data)


def test_native_import_omits_idle_sites_in_nested_control_flow() -> None:
    """Referenced physical IDs dominate nested blocks without importing idle sites."""
    circuit = QuantumCircuit(65535, 2)
    circuit.x(60000)
    circuit.measure(60000, 0)
    with circuit.if_test((circuit.clbits[0], True)), circuit.for_loop(range(2)):
        circuit.x(42)
    program = QCProgram.from_qiskit(circuit, native=True)
    text = str(program)
    assert text.count("qc.static") == 2
    assert "qc.static 60000" in text
    assert "qc.static 42" in text
    restored = program.to_qiskit()
    assert restored.num_clbits == 2
    assert restored.num_qubits == 60001
    branch = restored.data[-1]
    loop = branch.operation.blocks[0].data[0]
    body = loop.operation.blocks[0]
    local = body.find_bit(body.data[0].qubits[0]).index
    enclosing = branch.operation.blocks[0].find_bit(loop.qubits[local]).index
    assert restored.find_bit(branch.qubits[enclosing]).index == 42
