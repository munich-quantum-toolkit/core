# Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
# Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
# All rights reserved.
#
# SPDX-License-Identifier: MIT
#
# Licensed under the MIT License

"""End-to-end PennyLane tests with the DDSIM QDMI device."""

from __future__ import annotations

import gc
import weakref
from typing import TYPE_CHECKING, cast

import numpy as np
import pytest

from mqt.core.mlir import (
    PayloadSpecification,
    ProgramCapability,
    ProgramConstraint,
    QCProgram,
    compile_program,
    submit_program,
)
from mqt.core.qdmi import Job, ProgramFormat, open_ddsim_device

if TYPE_CHECKING:
    from collections.abc import Callable
    from types import ModuleType

    from pennylane2.core.operator import Operator
    from pennylane2.measurements import CountsMP, ExpectationMP, ProbabilityMP, SampleMP, VarianceMP


pytestmark = pytest.mark.usefixtures("load_sdk")


def test_ddsim_session_width() -> None:
    """The simulator can have spare capacity beyond the declared wires."""
    from mqt.core.plugins.pennylane import DDSIMDevice

    device = DDSIMDevice(wires=["a", "b"], num_qubits=4)
    assert device.qdmi_device.qubits_num() == 4


@pytest.mark.parametrize("shots", [[64] * 5, [64, 32, 64, 32, 64]])
def test_seed_streams_do_not_depend_on_batching(shots: list[int]) -> None:
    """Give each program of a seeded device its own stream across submissions."""
    from mqt.core.plugins.pennylane import DDSIMDevice

    from .sdk import QuantumScript, ops, qp

    tapes = [
        QuantumScript([ops.Hadamard(wire) for wire in range(3)], [qp.sample(wires=range(3))], shots=count)
        for count in shots
    ]
    batched = DDSIMDevice(wires=3, seed=2**32 - 1, collection_threads=2)
    split = DDSIMDevice(wires=3, seed=2**32 - 1)

    expected = [np.asarray(result) for result in batched.execute(tapes)]
    actual = [np.asarray(result) for batch in (tapes[:2], tapes[2:4], tapes[4:]) for result in split.execute(batch)]

    # Equal shots share one multi-program job; interleaved shot groups fall back to single-program jobs.
    assert batched.submitted_jobs == (1 if len(set(shots)) == 1 else len(shots))
    for expected_samples, actual_samples in zip(expected, actual, strict=True):
        np.testing.assert_array_equal(actual_samples, expected_samples)
    first, second = (np.asarray(split.execute(tapes[0])) for _ in range(2))
    assert not np.array_equal(first, second)


@pytest.mark.parametrize("seed", [-1, 2**32, 1.0])
def test_seed_validation(seed: object) -> None:
    """Reject invalid DDSIM seeds."""
    from mqt.core.plugins.pennylane import DDSIMDevice, PennyLaneConfigurationError

    with pytest.raises(PennyLaneConfigurationError, match="seed"):
        DDSIMDevice(wires=1, seed=cast("int", seed))


def test_seeded_shot_copies_keep_streams_in_subsets() -> None:
    """Submitting nonconsecutive copies preserves samples and later streams."""
    from mqt.core.plugins.pennylane import DDSIMDevice

    from .sdk import QuantumScript, ops, qp

    tape = QuantumScript([ops.Hadamard(0)], [qp.sample(wires=0)], shots=[(64, 3)])
    reference = DDSIMDevice(wires=1, seed=17)
    expected = reference.execute(tape)
    device = DDSIMDevice(wires=1, seed=17)
    local = QuantumScript([], [qp.sample(wires=0)], shots=2)
    batch = device.prepare((local, tape))
    assert len(batch.programs) == 3
    batch.submit([2, 0])
    batch.submit()
    np.testing.assert_array_equal(batch.result()[1], expected)
    np.testing.assert_array_equal(device.execute(tape), reference.execute(tape))


def test_interrupted_stream_waits_for_submission(monkeypatch: pytest.MonkeyPatch) -> None:
    """An interrupted wait must publish and track the job only after submission."""
    from concurrent.futures import Future, ThreadPoolExecutor
    from unittest.mock import Mock

    from mqt.core.plugins.pennylane import DDSIMDevice

    from .sdk import QuantumScript, ops, qp

    def delayed(_pool: ThreadPoolExecutor, submit: Callable[[], None]) -> Future[None]:
        pending: Future[None] = Future()

        def complete() -> None:
            submit()
            pending.set_result(None)
            raise KeyboardInterrupt

        monkeypatch.setattr(pending, "result", Mock(side_effect=KeyboardInterrupt))
        monkeypatch.setattr(pending, "exception", complete)
        return pending

    monkeypatch.setattr(ThreadPoolExecutor, "submit", delayed)
    device = DDSIMDevice(wires=1)
    tape = QuantumScript([ops.X(0)], [qp.counts(wires=[0])], shots=3)
    with pytest.raises(KeyboardInterrupt):
        next(device.submit_batches([tape], batch_size=1))
    assert device.submitted_jobs == 1
    assert device.last_job is not None
    assert device.last_job.result() == ({"1": 3},)


def test_stream_preserves_shot_partitions_and_seeds() -> None:
    """Look-ahead must not submit or reserve seeds for an abandoned batch."""
    from contextlib import closing
    from threading import get_ident

    from mqt.core.plugins.pennylane import DDSIMDevice

    from .sdk import QuantumScript, ops, qp

    active = QuantumScript([ops.Hadamard(0)], [qp.sample(wires=0)], shots=[(32, 2)])
    local = QuantumScript([], [qp.sample(wires=0)], shots=32)
    tapes = (active, local, active)
    expected = DDSIMDevice(wires=1, seed=2**32 - 2).execute(tapes)
    device = DDSIMDevice(wires=1, seed=2**32 - 2)
    caller = get_ident()

    def track(**_kwargs: object) -> None:
        assert get_ident() == caller
        assert device.last_job is not None
        assert device.submitted_jobs == 1

    with qp.Tracker(device, callback=track), closing(device.submit_batches(iter(tapes), batch_size=2)) as stream:
        first = next(stream)
        assert device.last_job is first
        assert device.submitted_jobs == 1
    actual = (*first.result(), device.execute(active))
    for result, oracle in zip(actual, expected, strict=True):
        np.testing.assert_array_equal(result, oracle)


def test_multi_controlled_gate_uses_no_spare_device_wires() -> None:
    """Execute a gate occupying the entire session without extra target sites."""
    from mqt.core.plugins.pennylane import DDSIMDevice

    from .sdk import QuantumScript, ops, qp

    device = DDSIMDevice(wires=5, seed=42)
    tape = QuantumScript(
        [*(ops.Hadamard(wire) for wire in range(4)), ops.MultiControlledX(wires=range(5))],
        [qp.sample(wires=range(5))],
        shots=512,
    )
    samples = np.asarray(device.execute(tape))
    assert device.qdmi_device.qubits_num() == 5
    np.testing.assert_array_equal(samples[:, 4], np.prod(samples[:, :4], axis=1))
    assert np.any(samples[:, 4])


@pytest.mark.parametrize(("wires", "expected"), [(None, "01"), (["idle", "spare", "active"], "100")])
def test_public_tape_import_returns_all_declared_wires(wires: list[str] | None, expected: str) -> None:
    """Public import preserves default or explicit wire order and reads every wire."""
    from .sdk import QuantumScript, interface, ops, qp

    matrix = qp.math.array([[0, 1j], [1j, 0]], like=interface)
    tape = QuantumScript(
        [ops.BasisState([1, 1], ["active", "idle"]), ops.QubitUnitary(matrix, "idle")], [qp.sample(wires=["active"])]
    )
    device = open_ddsim_device(len(tape.wires if wires is None else wires))
    program = compile_program(QCProgram.from_pennylane(tape, wires=wires), target=device)
    job = submit_program(program, target=device, num_shots=3)
    assert job.wait()
    shots = job.get_shots()
    if program.result_layout is not None:
        shots = [program.result_layout.decode_bits(bits) for bits in shots]
    assert shots == [expected] * 3


def test_dynamic_wire_lifetimes() -> None:
    """A new ancilla starts in zero even if the previous one ended in one."""
    from mqt.core.plugins.pennylane import DDSIMDevice

    from .sdk import qp

    def circuit() -> None:
        qp.X("a")
        with qp.allocate(1) as first:
            qp.CNOT(["a", first[0]])
            qp.CNOT([first[0], "b"])
        with qp.allocate(1) as second:
            qp.CNOT([second[0], "a"])

    tape = qp.tape.make_qscript(circuit)()
    device = open_ddsim_device(3)
    program = compile_program(QCProgram.from_pennylane(tape), target=device)
    job = submit_program(program, target=device, num_shots=3)
    assert job.wait()
    shots = job.get_shots()
    if program.result_layout is not None:
        shots = [program.result_layout.decode_bits(bits) for bits in shots]
    assert shots == ["11"] * 3

    # QNode preprocessing defers the reset onto a spare device wire.
    @qp.qnode(DDSIMDevice(wires=["a", "b", "c", "d"]), shots=3)
    def run() -> SampleMP:
        circuit()
        return qp.sample(wires=["a", "b"])

    np.testing.assert_array_equal(run(), np.ones((3, 2)))


def test_plugin_registration_and_wire_order() -> None:
    """Load the device plugin and preserve named-wire order."""
    from mqt.core.plugins.pennylane import DDSIMDevice

    from .sdk import qp

    device = qp.device("mqt.ddsim.default", wires=["first", "second"], max_workers=1)
    assert device.qdmi_device.qubits_num() == 2

    @qp.qnode(device, shots=20)
    def circuit() -> CountsMP:
        qp.PauliX("first")
        return qp.counts(wires=["first", "second"])

    assert isinstance(device, DDSIMDevice)
    assert device.device_id == "mqt.ddsim.default"
    assert circuit() == {"10": 20}


def test_terminal_readout_preserves_named_wire_order() -> None:
    """Explicit receiver serialization preserves an asymmetric QNode result."""
    from .sdk import qp

    wires = ["idle", "active", "spare"]
    device = qp.device(
        "mqt.qdmi",
        device=open_ddsim_device(len(wires)),
        wires=wires,
        program_format=ProgramFormat.QASM3,
    )

    @qp.qnode(device, shots=4)
    def circuit() -> SampleMP:
        qp.X("active")
        return qp.sample(wires=["spare", "idle", "active"])

    np.testing.assert_array_equal(circuit(), np.tile([0, 0, 1], (4, 1)))


def test_parameter_shift_gradient() -> None:
    """Compute a finite sampled parameter-shift gradient through QDMI."""
    from .sdk import interface, ops, qp

    device = qp.device("mqt.ddsim.default", wires=1)

    @qp.qnode(device, shots=10_000, diff_method="parameter-shift")
    def circuit(angle: float) -> ExpectationMP:
        qp.RY(angle, 0)
        return qp.expval(ops.PauliZ(0))

    angle = qp.math.array(0.4, like=interface)
    with qp.Tracker(device) as tracker:
        gradient = qp.grad(circuit)(angle)

    assert np.isfinite(gradient)
    assert gradient == pytest.approx(-np.sin(0.4), abs=0.04)
    assert tracker.totals["executions"] >= 2


@pytest.mark.parametrize(
    "make_operations",
    [
        lambda qp: [qp.Hadamard(0), qp.PhaseShift(0.43, 0), qp.Hadamard(0)],
        lambda qp: [qp.Hadamard(0), qp.adjoint(qp.S)(0), qp.adjoint(qp.T)(0), qp.Hadamard(0)],
        lambda qp: [qp.SX(0), qp.adjoint(qp.SX)(1), qp.CNOT(wires=[1, 0])],
        lambda qp: [qp.IsingXX(0.37, wires=[0, 1])],
        lambda qp: [qp.IsingYY(0.37, wires=[0, 1])],
        lambda qp: [qp.Hadamard(0), qp.ctrl(qp.GlobalPhase(0.73), control=0), qp.Hadamard(0)],
        lambda qp: [
            qp.Hadamard(0),
            qp.ctrl(qp.adjoint(qp.RY(0.73, 1)), control=0, control_values=[False]),
        ],
        lambda qp: [
            qp.Hadamard(0),
            qp.Hadamard(1),
            qp.IsingZZ(0.37, wires=[0, 1]),
            qp.Hadamard(0),
            qp.Hadamard(1),
        ],
    ],
    ids=["phase", "adjoint-st", "sx", "ising-xx", "ising-yy", "controlled-phase", "open-control", "ising-zz"],
)
def test_gate_semantics_against_pennylane_reference(make_operations: Callable[[ModuleType], list[Operator]]) -> None:
    """Match gate action using interference-sensitive sampled probabilities."""
    from .sdk import QuantumScript, ops, qp

    qdmi_device = qp.device("mqt.ddsim.default", wires=2)
    reference_device = qp.device("default.qubit", wires=2)
    operations = [ops.RY(-0.3, 0), ops.RX(0.3, 1), *make_operations(qp), ops.RX(1.2, 0), ops.RY(-1.2, 1)]
    sampled_tape = QuantumScript(operations, [qp.probs(wires=[0, 1])], shots=20_000)
    analytic_tape = QuantumScript(operations, [qp.probs(wires=[0, 1])])

    (actual,) = qp.execute((sampled_tape,), qdmi_device, diff_method=None)
    (expected,) = qp.execute((analytic_tape,), reference_device, diff_method=None)

    np.testing.assert_allclose(actual, expected, atol=0.025)


def test_leading_state_preparation() -> None:
    """Decompose a batched state preparation at the start of a circuit."""
    from .sdk import qp

    features = np.array([[1, 2, 3, 4], [4, 1, 0, 2]]) / np.sqrt([[30], [21]])

    @qp.qnode(qp.device("mqt.ddsim.default", wires=2), shots=20_000)
    def circuit() -> ProbabilityMP:
        qp.AmplitudeEmbedding(features, wires=[1, 0])
        return qp.probs(wires=[1, 0])

    np.testing.assert_allclose(circuit(), features**2, atol=0.025)


def test_invalid_native_program_prevents_batch_submission() -> None:
    """Validate every compiled tape before accepting any job in the batch."""
    from mqt.core.plugins.pennylane import DDSIMDevice, PennyLaneTranslationError

    from .sdk import QuantumScript, ops, qp

    device = DDSIMDevice(wires=1)
    tape = QuantumScript([ops.X(0)], [qp.sample(wires=[0])], shots=2)
    samples = device.execute(tape)
    previous = device.last_job
    assert previous is not None
    invalid = QuantumScript([ops.RY(np.nan, 0)], [qp.sample(wires=[0])], shots=2)
    with pytest.raises(PennyLaneTranslationError, match="finite"):
        device.execute((tape, invalid))
    with pytest.raises(PennyLaneTranslationError, match="finite"):
        next(device.submit_batches((tape, invalid), batch_size=2))
    assert device.submitted_jobs == 1
    assert device.last_job is None
    np.testing.assert_array_equal(previous.result(), samples)
    # A rejected tape leaves the device able to compile the next one.
    np.testing.assert_array_equal(device.execute(tape), samples)


def test_qaoa_application() -> None:
    """Optimize one finite-shot MaxCut QAOA step through the real QDMI device."""
    from .sdk import interface, ops, qp

    edges = [(0, 1), (0, 2), (1, 2), (2, 3)]
    cost_hamiltonian = qp.sum(*(0.5 * (ops.Z(u) @ ops.Z(v) - ops.I(u)) for u, v in edges))
    mixer_hamiltonian = qp.sum(*(qp.X(wire) for wire in range(4)))
    device = qp.device("mqt.ddsim.default", wires=4)

    def ansatz(parameters: np.ndarray) -> None:
        for wire in range(4):
            qp.Hadamard(wire)
        qp.ApproxTimeEvolution(cost_hamiltonian, parameters[0], 1)
        qp.ApproxTimeEvolution(mixer_hamiltonian, parameters[1], 1)

    @qp.qnode(device, shots=200, diff_method="parameter-shift")
    def cost(parameters: np.ndarray) -> ExpectationMP:
        ansatz(parameters)
        return qp.expval(cost_hamiltonian)

    parameters = qp.math.array([0.5, 0.5], like=interface)
    initial_cost = cost(parameters)
    reference = qp.QNode(cost.func, qp.device("default.qubit", wires=4))
    optimized = parameters - 0.15 * qp.grad(cost)(parameters)

    assert initial_cost == pytest.approx(float(reference(parameters)), abs=0.4)
    assert np.all(np.isfinite(optimized))
    assert not np.allclose(optimized, parameters)
    assert device.submitted_jobs > 1


def test_single_bit_feedback_without_spare_wires() -> None:
    """Reuse the acquisition unless the measured wire changes after feedback."""
    from mqt.core.plugins.pennylane import PennyLaneValidationError

    from .sdk import qp

    device = qp.device("mqt.ddsim.default", wires=["a", "b"])

    def circuit(*, invert: bool) -> CountsMP:
        qp.X("a")
        bit = qp.measure("a")
        qp.cond(~bit if invert else bit, qp.X)("b")
        if not invert:
            qp.X("a")
        return qp.counts(wires=["b", "a"])

    run = qp.qnode(device, shots=4)(circuit)
    assert run(invert=False) == {"10": 4}
    assert run(invert=True) == {"01": 4}

    @qp.qnode(device, shots=4)
    def both() -> CountsMP:
        bit = qp.measure("a")
        qp.cond(bit, qp.X, qp.Hadamard)("b")
        qp.cond(~bit, qp.Hadamard)("b")
        return qp.counts(wires=["b"])

    assert both() == {"0": 4}
    deferred = qp.qnode(device, shots=4, mcm_method="deferred")(circuit)
    with pytest.raises(PennyLaneValidationError, match="more wires"):
        deferred(invert=False)


def test_register_equality_feedback(monkeypatch: pytest.MonkeyPatch) -> None:
    """Defer joint predicates on targets that only compare a register with a constant."""
    from .sdk import qp

    branch = ProgramCapability(
        ProgramCapability.FORWARD_BRANCHING, constraints=[ProgramConstraint("requires-register-equality", 1)]
    )
    monkeypatch.setattr(PayloadSpecification, "capabilities", [branch])
    device = qp.device("mqt.ddsim.default", wires=3)

    def circuit(*, joint: bool) -> CountsMP:
        bit = qp.measure(0)
        qp.cond(bit + qp.measure(1) == 1 if joint else bit, qp.X)(2)
        return qp.counts(wires=[2])

    for joint in (False, True):
        tape = qp.tape.make_qscript(circuit)(joint=joint).copy(shots=4)
        (prepared,), _ = device.preprocess_transforms()((tape,))
        assert any(isinstance(op, qp.ops.MidMeasure) for op in prepared.operations) is not joint


def test_measurement_expressions() -> None:
    """Preserve operand order and conditions on multi-wire gates."""
    from .sdk import qp

    @qp.qnode(qp.device("mqt.ddsim.default", wires=4), shots=4)
    def circuit(a: int, b: int) -> CountsMP:
        if a:
            qp.X(0)
        if b:
            qp.X(1)
        qp.X(2)
        left = qp.measure(0)
        right = qp.measure(1)
        qp.cond(left > right, qp.CNOT)(wires=[2, 3])
        qp.cond(left + right == 1, qp.X)(2)
        qp.X(0)
        qp.X(1)
        return qp.counts(wires=[2, 3])

    for a in range(2):
        for b in range(2):
            assert circuit(a, b) == {f"{int(a == b)}{int(a > b)}": 4}


def test_complementary_measurement_conditions_share_a_branch() -> None:
    """An inverted condition with an else arm should still use just one branch."""
    from .sdk import qp

    def circuit() -> None:
        bit = qp.measure(0)
        qp.cond(~bit, qp.X, qp.Hadamard)(1)
        qp.cond(bit == 0, qp.X)(1)
        qp.cond(bit == 1, qp.Hadamard)(1)

    program = QCProgram.from_pennylane(qp.tape.make_qscript(circuit)())
    assert program.operation_counts()["scf.if"] == 1


def test_measurement_scalar_promotion() -> None:
    """PennyLane uses Python for comparisons and NumPy for logical operations."""
    from .sdk import qp

    @qp.qnode(qp.device("mqt.ddsim.default", wires=5), shots=4)
    def circuit() -> CountsMP:
        a, b = qp.measure(0), qp.measure(1)
        qp.cond((~a) + (~b) == 1, qp.X)(2)
        qp.cond((a == 0) + (b == 0) == 1, qp.X)(3)
        qp.cond(((2 * (1 - a)) ^ b) == 1, qp.X)(4)
        return qp.counts(wires=[2, 3, 4])

    assert circuit() == {"101": 4}


def test_tapes_without_static_wires() -> None:
    """Import a global phase and dynamic wires without any labeled wire."""
    from .sdk import qp

    def circuit() -> None:
        qp.GlobalPhase(0.1)
        with qp.allocate(1) as wire:
            qp.X(wire[0])

    counts = QCProgram.from_pennylane(qp.tape.make_qscript(circuit)()).operation_counts()
    assert counts["qc.gphase"] == counts["qc.x"] == 1


def test_conditional_block_reuses_predicate() -> None:
    """Import a shared parity once, even before compiler cleanup."""
    from .sdk import qp

    def body() -> None:
        qp.X(2)
        qp.Y(3)

    def circuit() -> None:
        qp.cond(qp.measure(0) ^ qp.measure(1), body)()

    counts = QCProgram.from_pennylane(qp.tape.make_qscript(circuit)()).operation_counts()
    assert counts["arith.xori"] == 1
    assert counts["scf.if"] == 1
    assert counts["qc.x"] == counts["qc.y"] == 1


def test_wide_measurement_expression() -> None:
    """Trace one XOR per additional measurement, even on a fully occupied device."""
    from .sdk import qp

    @qp.qnode(qp.device("mqt.ddsim.default", wires=33), shots=4)
    def circuit() -> CountsMP:
        qp.X(13)
        parity = qp.measure(0)
        for wire in range(1, 32):
            parity ^= qp.measure(wire)
        qp.cond(parity, qp.X)(32)
        return qp.counts(wires=[32])

    assert circuit() == {"1": 4}


def test_reject_python_branch_on_measurement() -> None:
    """A traced bit has no concrete truth value at import time."""
    from .sdk import qp

    def circuit() -> None:
        bit = qp.measure(0)
        condition = qp.ops.MeasurementValue(bit.measurements, lambda x: 1 if x else 0)
        qp.cond(condition, qp.X)(1)

    with pytest.raises(TypeError, match="Python control flow"):
        QCProgram.from_pennylane(qp.tape.make_qscript(circuit)())


def test_reject_overflowing_measurement_arithmetic() -> None:
    """Integer promotion must not turn a positive result into a negative one."""
    from .sdk import qp

    def circuit() -> None:
        qp.cond(qp.measure(0) * (1 << 62) * 2 > 0, qp.X)(1)

    with pytest.raises(ValueError, match="64-bit"):
        QCProgram.from_pennylane(qp.tape.make_qscript(circuit)())


@pytest.mark.parametrize("wires", [["control", "spare", "target"], [7, 3, 9], [0, 1, 2]])
def test_deferred_measurements_reuse_spare_device_wires(wires: list[str] | list[int]) -> None:
    """Keep reset and feedback semantics when an unused wire is not last."""
    from .sdk import qp

    device = qp.device("mqt.ddsim.default", wires=wires)
    control, _, target = wires

    @qp.qnode(device, shots=5)
    def circuit() -> CountsMP:
        qp.X(control)
        measured = qp.measure(control, reset=True)
        qp.cond(measured, qp.X)(target)
        return qp.counts(wires=[target, control])

    assert circuit() == {"10": 5}


def test_deferred_measurements_preserve_work_wires() -> None:
    """Keep a nested gate's work wire distinct from temporary wire labels."""
    from .sdk import qp

    device = qp.device("mqt.ddsim.default", wires=[5, 6, 7, 8, 9, 0])

    @qp.qnode(device, shots=5)
    def circuit() -> CountsMP:
        qp.X(5)
        qp.X(6)
        qp.X(7)
        qp.adjoint(qp.MultiControlledX)(wires=[5, 6, 7, 8], work_wires=[0])
        measured = qp.measure(8, reset=True)
        qp.cond(measured, qp.X)(5)
        return qp.counts(wires=[5, 8])

    assert circuit() == {"00": 5}


def test_device_requires_qnode_shots() -> None:
    """Do not submit a DDSIM job when a QNode omits its shot budget."""
    from mqt.core.plugins.pennylane import PennyLaneValidationError

    from .sdk import ops, qp

    device = qp.device("mqt.ddsim.default", wires=1)

    @qp.qnode(device)
    def circuit() -> ExpectationMP:
        return qp.expval(ops.Z(0))

    with pytest.raises(PennyLaneValidationError, match="finite number of shots"):
        circuit()
    assert device.submitted_jobs == 0
    assert qp.set_shots(circuit, shots=5)() == pytest.approx(1.0)


def test_replaced_job_is_released_without_cycle_collection() -> None:
    """Reference counting releases a completed batch and its native jobs once ``last_job`` moves on."""
    from mqt.core.plugins.pennylane import DDSIMDevice

    from .sdk import QuantumScript, ops, qp

    device = DDSIMDevice(wires=1)
    tape = QuantumScript([ops.PauliX(0)], [qp.sample(wires=[0])], shots=4)
    gc.disable()
    try:
        job = device.submit(tape)
        job.result()
        released = weakref.ref(job)
        del job
        device.execute(tape)
        assert released() is None
    finally:
        gc.enable()


@pytest.mark.parametrize("aggregate", [False, True])
def test_postprocessor_recovers_forward_measurements(monkeypatch: pytest.MonkeyPatch, *, aggregate: bool) -> None:
    """Retained PennyLane postprocessing reconstructs broadcasts, shot vectors, and measurements."""
    from mqt.core.plugins.pennylane import DDSIMDevice, PennyLaneJob

    from .sdk import ops, qp

    device = DDSIMDevice(wires=1, max_retries=3)

    @qp.qnode(device, shots=[(8, 2), 16], diff_method=None)
    def circuit(
        angles: np.ndarray,
    ) -> tuple[ExpectationMP, ProbabilityMP, VarianceMP] | tuple[ExpectationMP, ProbabilityMP, VarianceMP, SampleMP]:
        qp.RY(angles, 0)
        measurements = (qp.expval(ops.Z(0)), qp.probs(wires=[0]), qp.var(2 * qp.Z(0)))
        return measurements if aggregate else (*measurements, qp.sample(2 * qp.Z(0)))

    angles = np.array([0.0, np.pi])
    expected = circuit(angles)
    for partition in expected:
        np.testing.assert_array_equal(partition[2], [0, 0])
        if not aggregate:
            np.testing.assert_array_equal(partition[3][0], 2)
            np.testing.assert_array_equal(partition[3][1], -2)
    tapes, postprocess = qp.workflow.construct_batch(circuit, level="device")(angles)
    original = PennyLaneJob._readout  # ruff:ignore[private-member-access] Inject a failure after native submission.
    reads = []

    def read(batch: PennyLaneJob, index: int, job: Job, program_index: int) -> object:
        reads.append((job, program_index))
        if len(reads) == 2:
            raise KeyboardInterrupt
        return original(batch, index, job, program_index)

    monkeypatch.setattr(PennyLaneJob, "_readout", read)
    with pytest.raises(KeyboardInterrupt):
        device.execute(tapes)
    batch = device.last_job
    assert batch is not None
    submitted = device.submitted_jobs
    recovered = postprocess(batch.result())[0]
    np.testing.assert_equal(recovered, expected)
    assert device.submitted_jobs == submitted
    assert reads.count(reads[0]) == 1
