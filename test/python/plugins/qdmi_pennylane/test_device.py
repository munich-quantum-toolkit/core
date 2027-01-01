# Copyright (c) 2023 - 2027 Chair for Design Automation, TUM
# Copyright (c) 2025 - 2027 Munich Quantum Software Company GmbH
# All rights reserved.
#
# SPDX-License-Identifier: MIT
#
# Licensed under the MIT License

"""PennyLane configuration, native batching, and retained-job integration."""

from __future__ import annotations

import warnings
from functools import partial
from importlib.util import find_spec
from typing import TYPE_CHECKING, Any, cast

import numpy as np
import pytest
from typing_extensions import override

from mqt.core import UntestedVersionWarning
from mqt.core.mlir import CompilationOptions, QCProgram, TargetEnvironment, serialize_program
from mqt.core.qdmi import Job as QDMIJobHandle
from mqt.core.qdmi import ProgramFormat, open_ddsim_device

if TYPE_CHECKING:
    from collections.abc import Sequence

    from pennylane2.measurements import SampleMP

    from mqt.core.mlir import CompiledProgram
    from mqt.core.plugins.pennylane import QDMIDevice
    from mqt.core.typing import QDMISessionParameters


pytestmark = pytest.mark.usefixtures("load_sdk")


@pytest.fixture(scope="module")
def ddsim_device() -> partial[QDMIDevice]:
    """Create a factory for generic QDMI adapters.

    Returns:
        A factory with idle sites beyond the largest eight-wire circuit.
    """
    from mqt.core.plugins.pennylane import QDMIDevice

    return partial[QDMIDevice](
        QDMIDevice,
        device=open_ddsim_device(16),
    )


@pytest.mark.parametrize("installed", ["0.14.1", "0.16.0b2", "1.0.0rc1", "1.0.0"])
def test_rejects_incompatible_catalyst_abi(monkeypatch: pytest.MonkeyPatch, installed: str) -> None:
    """Reject unsupported runtimes before they can call an incompatible C++ vtable."""
    from mqt.core.plugins.pennylane import PennyLaneConfigurationError, QDMIDevice

    monkeypatch.setattr("mqt.core.plugins.pennylane.device.version", lambda _name: installed)
    with pytest.raises(PennyLaneConfigurationError, match="unsupported device ABI"):
        QDMIDevice.get_c_interface()


def test_plugin_device_id() -> None:
    """Open a registered device by the same keyword as a live session."""
    from .sdk import qp

    device = qp.device("mqt.qdmi", device="mqt.ddsim.default", wires=2)
    assert device.device_id == "mqt.ddsim.default"


def test_validates_configuration_and_width() -> None:
    """Reject invalid configuration before executing a circuit."""
    from mqt.core.plugins.pennylane import PennyLaneConfigurationError, QDMIDevice

    provider = open_ddsim_device(16)
    with pytest.raises(PennyLaneConfigurationError, match="unknown"):
        QDMIDevice(
            "mqt.ddsim.default",
            session_parameters=cast("QDMISessionParameters", {"unknown": "value"}),
        )
    with pytest.raises(PennyLaneConfigurationError, match="wires were requested"):
        QDMIDevice(device=provider, wires=provider.qubits_num() + 1)
    with pytest.raises(PennyLaneConfigurationError, match="registered device ID"):
        QDMIDevice(None)  # ty: ignore[invalid-argument-type] Invalid device supplied at runtime.
    with pytest.raises(PennyLaneConfigurationError, match="session_parameters"):
        QDMIDevice(device=provider, session_parameters={"token": "unused"})
    with pytest.raises(PennyLaneConfigurationError, match="incompatible"):
        QDMIDevice(device=provider, job_parameters={"seed": 42})  # ty: ignore[invalid-argument-type] Exercise a non-slot key.


@pytest.mark.parametrize("options", [{"max_retries": -1}, {"max_retries": True}, {"collection_threads": 0}])
def test_invalid_limits(options: dict[str, Any]) -> None:
    """Reject invalid retry and thread limits."""
    from mqt.core.plugins.pennylane import PennyLaneConfigurationError, QDMIDevice

    with pytest.raises(PennyLaneConfigurationError, match=next(iter(options))):
        QDMIDevice("mqt.ddsim.default", **options)


@pytest.mark.parametrize("all_wires", [False, True])
def test_compiles_only_requested_wires(ddsim_device: partial[QDMIDevice], *, all_wires: bool) -> None:
    """A small tape does not turn idle device wires into readout obligations."""
    from .sdk import QuantumScript, ops, qp

    device = ddsim_device(wires=8)
    tape = QuantumScript([ops.X(7)], [qp.sample() if all_wires else qp.sample(wires=[7])], shots=2)
    result = device.execute(tape)
    expected = [0] * 7 + [1] if all_wires else [1]
    np.testing.assert_array_equal(result, np.tile(expected, (2, 1)))
    assert device.last_job is not None
    entry = device.last_job.entries[0]
    assert isinstance(entry.result, np.ndarray)
    assert entry.result.shape == (2, 8 if all_wires else 1)


def test_forwards_device_seed(ddsim_device: partial[QDMIDevice]) -> None:
    """The device seed reaches the provider through native submission."""
    from .sdk import QuantumScript, ops, qp

    tape = QuantumScript([ops.Hadamard(0)], [qp.sample(wires=[0, 1])], shots=64)
    job = ddsim_device(wires=2, seed=42).submit(tape)
    handle = job.entries[0].attempts[0].handle
    assert handle is not None
    assert handle.seed == 42


def test_submit_exposes_native_jobs_before_collection(ddsim_device: partial[QDMIDevice]) -> None:
    """Retain real provider handles without waiting or decoding the batch."""
    from .sdk import QuantumScript, ops, qp

    device = ddsim_device(wires=2)
    tapes = (
        QuantumScript([ops.X(0)], [qp.sample(wires=[1, 0])], shots=[2, 3, 2]),
        QuantumScript([ops.X(1)], [qp.sample(wires=[1, 0])], shots=3),
    )
    with qp.Tracker(device) as tracker:
        job = device.submit(tapes)
        assert device.last_job is job
        assert len(job.entries) == 4
        assert all(entry.result is None for entry in job.entries)
        for entry in job.entries:
            handle = entry.attempts[0].handle
            assert handle is not None
            assert handle.id
        assert device.submitted_jobs == 2
        results = job.result()
    assert tracker.totals == {"batches": 1, "batch_len": 2, "executions": 4, "shots": 10}
    for result, shots, expected in zip((*results[0], results[1]), (2, 3, 2, 3), [[0, 1]] * 3 + [[1, 0]], strict=True):
        np.testing.assert_array_equal(result, np.tile(expected, (shots, 1)))


def test_submit_retains_measurement_wires(ddsim_device: partial[QDMIDevice]) -> None:
    """Editing a submitted tape cannot redirect its counts to another wire."""
    from .sdk import QuantumScript, ops, qp

    device = ddsim_device(wires=2)
    tape = QuantumScript([ops.X(0), ops.Z(1)], [qp.counts(wires=[0])], shots=3)
    job = device.submit(tape)
    tape.measurements[0] = qp.counts(wires=[1])
    assert job.result() == {"1": 3}


def test_tracker_cannot_submit_pending_shot_copy(ddsim_device: partial[QDMIDevice]) -> None:
    """Keep accepted work and allow recovery after a tracker tries to submit the next group."""
    from mqt.core.plugins.pennylane import PennyLaneExecutionError

    from .sdk import QuantumScript, ops, qp

    device = ddsim_device(wires=1, collection_threads=8)
    tape = QuantumScript([ops.X(0)], [qp.counts(wires=[0])], shots=[2, 3])

    def submit_next(**_kwargs: object) -> None:
        if device.submitted_jobs == 1:
            assert device.last_job is not None
            device.last_job.submit([1])

    with qp.Tracker(device, callback=submit_next), pytest.raises(PennyLaneExecutionError, match="already in progress"):
        device.submit(tape)
    job = device.last_job
    assert job is not None
    job.submit()
    assert job.result() == ({"1": 2}, {"1": 3})
    assert device.submitted_jobs == 2


def test_empty_batch_keeps_execution_state(ddsim_device: partial[QDMIDevice]) -> None:
    """Empty execution does not compile, submit, or record a batch."""
    from .sdk import qp

    device = ddsim_device(wires=2)
    with qp.Tracker(device) as tracker:
        assert device.execute(()) == ()
    assert device.last_job is None
    assert device.submitted_jobs == 0
    assert tracker.totals == {}
    assert device.submit(()).result() == ()


def test_submitted_jobs_accumulate_across_batches(ddsim_device: partial[QDMIDevice]) -> None:
    """Count each native submission once, including repeated shot partitions."""
    from .sdk import QuantumScript, ops, qp

    device = ddsim_device(wires=2)
    tape = QuantumScript([ops.X(0)], [qp.sample(wires=[0, 1])], shots=[(5, 2), 7])
    device.execute(tape)
    device.execute(tape)
    assert device.submitted_jobs == 4


@pytest.mark.parametrize("max_retries", [0, 3])
def test_retry_shot_copies_preserves_order_and_tracking(
    ddsim_device: partial[QDMIDevice], monkeypatch: pytest.MonkeyPatch, max_retries: int
) -> None:
    """Inject one failed job while retaining real compiled programs and jobs."""
    from mqt.core.plugins.pennylane import PennyLaneExecutionError

    from .sdk import QuantumScript, ops, qp

    original_check = QDMIJobHandle.check
    failed: QDMIJobHandle | None = None

    def check(job: QDMIJobHandle) -> QDMIJobHandle.Status:
        nonlocal failed
        if failed is None:
            failed = job
        if job is failed:
            return QDMIJobHandle.Status.FAILED
        return original_check(job)

    monkeypatch.setattr(QDMIJobHandle, "check", check)
    wires = ["left", "idle", "right"]
    device = ddsim_device(
        wires=wires,
        max_retries=max_retries,
        program_format=ProgramFormat.QASM3,
    )
    program = serialize_program(
        QCProgram.from_openqasm_str("""
            OPENQASM 3.0;
            include "stdgates.inc";
            output bit[3] result;
            x $2;
            result[0] = measure $2;
            result[1] = measure $1;
            result[2] = measure $0;
            """),
        target=TargetEnvironment.from_device(device.qdmi_device, program_format=ProgramFormat.QASM3),
    )
    assert program.result_layout is not None
    assert program.result_layout.bits == [2, 1, 0]
    monkeypatch.setattr(device, "prepare_program", lambda _tape: program)
    tape = QuantumScript([ops.X("right")], [qp.sample(wires=["right", "left", "idle"])], shots=[2, 3, 4])

    with qp.Tracker(device) as tracker:
        if max_retries:
            result = device.execute(tape)
        else:
            job = device.submit(tape)
            with pytest.raises(PennyLaneExecutionError) as caught:
                job.result()
            assert caught.value.job is device.last_job
            assert device.last_job is not None
            device.last_job.resubmit([0])
            result = device.last_job.result()
    reference = qp.device("default.qubit", wires=wires)
    (expected,) = qp.execute((tape,), reference, diff_method=None)
    for actual, oracle in zip(result, expected, strict=True):
        np.testing.assert_array_equal(actual, oracle)
    assert device.submitted_jobs == 4
    assert tracker.totals == {"batches": 1, "batch_len": 1, "executions": 4, "shots": 11}
    assert device.last_job is not None
    assert [(entry.input_index, entry.shot_index) for entry in device.last_job.entries] == [(0, 0), (0, 1), (0, 2)]
    assert device.last_job.entries[0].automatic_retries == int(bool(max_retries))


@pytest.mark.parametrize("compiled", [False, True])
def test_openqasm2_execution(
    ddsim_device: partial[QDMIDevice], capfd: pytest.CaptureFixture[str], *, compiled: bool
) -> None:
    """The shared compiler applies the format and compile options in both PennyLane paths."""
    from .sdk import qp

    if compiled and find_spec("catalyst") is None:
        pytest.skip("Install Catalyst to run compiled device tests.")
    device = ddsim_device(
        wires=2,
        program_format=ProgramFormat.QASM2,
        compile_options=CompilationOptions(enable_timing=True),
    )

    @qp.qnode(device, shots=16)
    def circuit() -> SampleMP:
        qp.PauliX(1)
        return qp.sample(wires=[1, 0])

    execute = qp.qjit(circuit, capture=False) if compiled else circuit
    capfd.readouterr()
    np.testing.assert_array_equal(execute(), np.tile([1, 0], (16, 1)))
    assert "Execution time report" in capfd.readouterr().err


def test_subclass_observes_each_compiled_program() -> None:
    """An override of prepare_program sees each tape's program in batch order."""
    from mqt.core.plugins.pennylane import QDMIDevice

    from .sdk import QuantumScript, ops, qp

    class RecordingDevice(QDMIDevice):
        programs: list[CompiledProgram | None]

        @override
        def prepare_program(self, tape: QuantumScript) -> CompiledProgram | None:
            program = super().prepare_program(tape)
            self.programs.append(program)
            return program

    device = RecordingDevice(device=open_ddsim_device(16), wires=2)
    device.programs = []
    tapes = (
        QuantumScript([ops.X(1)], [qp.sample(wires=[1, 0])], shots=2),
        QuantumScript([], [qp.sample(wires=[0])], shots=2),
        QuantumScript([ops.X(0)], [qp.sample(wires=[0])], shots=3),
    )
    results = device.execute(tapes)
    expected = qp.execute(tapes, qp.device("default.qubit", wires=2), diff_method=None)
    for actual, oracle in zip(results, expected, strict=True):
        np.testing.assert_array_equal(actual, oracle)
    assert [program and program.result_width for program in device.programs] == [2, None, 1]
    assert all(program.payload for program in device.programs if program)
    assert device.submitted_jobs == 2


def test_catalyst_patch_does_not_warn(monkeypatch: pytest.MonkeyPatch) -> None:
    """Patch releases share the tested minor interface and have a header canary."""
    from mqt.core.plugins.pennylane import QDMIDevice

    from .sdk import qp

    monkeypatch.setattr(
        "mqt.core.plugins.pennylane.device.version", lambda _name: "0.15.1" if qp.__name__ == "pennylane" else "0.16.1"
    )
    monkeypatch.setattr(QDMIDevice, "_warned_catalyst_version", False)
    with warnings.catch_warnings(record=True) as recorded:
        warnings.simplefilter("always")
        QDMIDevice.get_c_interface()
    assert not recorded


@pytest.mark.parametrize("installed", ["0.17.0", "0.17.0.dev1"])
def test_new_catalyst_abi(monkeypatch: pytest.MonkeyPatch, installed: str) -> None:
    """Newer runtimes require PennyLane 2 and warn once before use."""
    from mqt.core.plugins.pennylane import PennyLaneConfigurationError, QDMIDevice

    from .sdk import qp

    monkeypatch.setattr("mqt.core.plugins.pennylane.device.version", lambda _name: installed)
    if qp.__name__ == "pennylane":
        with pytest.raises(PennyLaneConfigurationError, match="unsupported device ABI"):
            QDMIDevice.get_c_interface()
        return
    monkeypatch.setattr(QDMIDevice, "_warned_catalyst_version", False)
    with pytest.warns(UntestedVersionWarning, match="interface change can crash"):
        assert QDMIDevice.get_c_interface()[0] == "MQTQDMI"
    with warnings.catch_warnings(record=True) as recorded:
        warnings.simplefilter("always")
        QDMIDevice.get_c_interface()
    assert not recorded


def test_local_results_need_no_provider_job(ddsim_device: partial[QDMIDevice]) -> None:
    """Empty readout and untouched measured wires are completed locally."""
    from .sdk import QuantumScript, qp

    device = ddsim_device(wires=2)
    empty = QuantumScript([], [], shots=[2, 3])
    measured = QuantumScript(
        [],
        [qp.counts(all_outcomes=True), qp.probs(wires=[1]), qp.sample(wires=[1, 0])],
        shots=[2, 3],
    )
    empty_results, measurements = device.execute((empty, measured))
    assert empty_results == ((), ())
    for shots, (counts, probabilities, samples) in zip((2, 3), measurements, strict=True):
        assert counts == {"00": shots, "01": 0, "10": 0, "11": 0}
        np.testing.assert_array_equal(probabilities, [1, 0])
        np.testing.assert_array_equal(samples, np.zeros((shots, 2)))
    assert device.submitted_jobs == 0
    assert device.last_job is not None
    assert all(entry.result is not None for entry in device.last_job.entries)


def test_aggregate_readout_preserves_wires_and_shot_partitions(ddsim_device: partial[QDMIDevice]) -> None:
    """Histograms retain all-wire measurements, subset ordering, and cached results."""
    from .sdk import QuantumScript, ops, qp

    wires = ["left", "idle", "right"]
    device = ddsim_device(wires=wires)
    tape = QuantumScript(
        [ops.X("right")],
        [
            qp.probs(),
            qp.counts(),
            qp.measurements.CountsMP(wires=qp.wires.Wires(["right"]), eigvals=np.array([3, 5])),
            qp.counts(wires=["right", "left"], all_outcomes=True),
            qp.expval(2 * qp.Z("right")),
            qp.var(2 * qp.Z("left")),
            qp.measurements.ExpectationMP(wires=qp.wires.Wires(["right"]), eigvals=np.array([1j, -1j])),
        ],
        shots=[2, 3],
    )
    batch = device.submit(tape)
    actual = batch.result()
    (expected,) = qp.execute((tape,), qp.device("default.qubit", wires=wires), diff_method=None)
    np.testing.assert_equal(actual, expected)
    np.testing.assert_equal([entry.result for entry in batch.entries], actual)
    retained = batch.entries[0].result
    np.testing.assert_equal(batch.result(), actual)
    assert batch.collect()[0].result is retained

    counts_tape = tape.copy(measurements=[qp.counts(all_outcomes=True)])
    (counts,) = device.execute((counts_tape,))
    (expected_counts,) = qp.execute((counts_tape,), qp.device("default.qubit", wires=wires), diff_method=None)
    assert counts == expected_counts


def test_custom_measurement_keeps_sample_processing(ddsim_device: partial[QDMIDevice]) -> None:
    """A custom sample processor is not replaced by inherited counts processing."""
    from .sdk import QuantumScript, ops, qp

    class TwiceExpectation(qp.measurements.ExpectationMP):
        @override
        def process_samples(
            self,
            samples: Sequence[complex],
            wire_order: qp.wires.Wires,
            shot_range: tuple[int, ...] | None = None,
            bin_size: int | None = None,
        ) -> np.ndarray:
            return 2 * super().process_samples(samples, wire_order, shot_range, bin_size)

    tape = QuantumScript([ops.X(0)], [TwiceExpectation(qp.Z(0))], shots=2)
    assert ddsim_device(wires=1).execute(tape) == -2
