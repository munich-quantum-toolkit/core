# Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
# Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
# All rights reserved.
#
# SPDX-License-Identifier: MIT
#
# Licensed under the MIT License

"""Native Qiskit integration with DDSIM jobs."""

from __future__ import annotations

from collections import Counter
from typing import TYPE_CHECKING, cast
from unittest.mock import DEFAULT, MagicMock

import numpy as np
import pytest
from qiskit import QuantumCircuit
from qiskit.circuit import ClassicalRegister, Clbit, Parameter
from qiskit.primitives.containers import BitArray
from qiskit.primitives.containers.estimator_pub import EstimatorPub
from qiskit.primitives.containers.sampler_pub import SamplerPub
from qiskit.providers import JobError
from qiskit.quantum_info import SparsePauliOp

from mqt.core.mlir import (
    CompilationOptions,
    CompiledProgram,
    PayloadSpecification,
    TargetEnvironment,
    compile_program,
    serialize_program,
)
from mqt.core.plugins.qiskit import (
    CircuitValidationError,
    JobExecutionError,
    JobSubmissionError,
    QDMIBackend,
    QDMIJob,
)
from mqt.core.plugins.qiskit import job as job_module
from mqt.core.qdmi import Job, ProgramFormat, open_ddsim_device

if TYPE_CHECKING:
    from collections.abc import Iterator


@pytest.mark.parametrize("memory", [False, True])
def test_batch_order_and_repeated_reads(ddsim_backend: QDMIBackend, *, memory: bool) -> None:
    """Keep experiment order, native handle identity and the cached Qiskit result."""
    circuits = [QuantumCircuit(2, 2, name=f"circuit-{i}") for i in range(3)]
    circuits[1].x(0)
    circuits[2].x(1)
    for circuit in circuits:
        circuit.measure(range(2), range(2))
    job = ddsim_backend.run(circuits, shots=4, memory=memory, collection_threads=8)
    job.submit()
    (submission,) = job.submissions
    assert isinstance(submission.handle, Job)
    assert submission.inputs == [0, 1, 2]
    result = job.result()
    assert [result.get_counts(circuit.name) for circuit in circuits] == [{"00": 4}, {"01": 4}, {"10": 4}]
    assert job.result() is result
    assert job.job_id() == result.job_id


def test_memory_order_registers_and_correlations(ddsim_backend: QDMIBackend) -> None:
    """Preserve provider order and correlations through Qiskit's register containers."""
    backend = ddsim_backend
    backend.set_options(seed_simulator=77)
    qc = QuantumCircuit(3)
    qc.add_register(ClassicalRegister(1, "a"), ClassicalRegister(2, "b"))
    qc.h(range(3))
    qc.metadata = {"experiment": "joint"}
    qc.measure(range(3), range(3))
    job = backend.run(qc, shots=64, memory=True)
    result = job.result()
    handle = job.submissions[0].handle
    samples = handle.get_shots()
    assert result.get_memory() == [f"{s[:2]} {s[2]}" for s in samples]
    assert result.get_counts() == Counter(result.get_memory())
    pub = backend.sampler(seed_simulator=77).run([qc], shots=64).result()[0]
    assert pub.metadata == {"shots": 64, "circuit_metadata": qc.metadata}
    joint = pub.join_data()
    assert isinstance(joint, BitArray)
    assert joint.get_bitstrings() == samples
    qc.add_register(ClassicalRegister(bits=[qc.clbits[2], qc.clbits[0]], name="cross"))
    shared = backend.sampler(seed_simulator=77).run([qc], shots=64).result()[0]
    assert shared.data["a"].get_bitstrings() == [s[2] for s in samples]
    assert shared.data["b"].get_bitstrings() == [s[:2] for s in samples]
    assert shared.data["cross"].get_bitstrings() == [s[2] + s[0] for s in samples]


def test_result_header_snapshot(ddsim_backend: QDMIBackend) -> None:
    """Changes to a circuit after submission cannot change an existing job's result layout."""
    backend = ddsim_backend
    qc = QuantumCircuit(1, 1, name="original", metadata={"experiment": 1})
    job = backend.run(qc, shots=4, memory=True)
    qc.name = "changed"
    qc.metadata["experiment"] = 2
    qc.add_register(ClassicalRegister(1, "later"))
    result = job.result()
    assert result.get_memory("original") == ["0"] * 4
    assert result.results is not None
    assert result.results[0].header == {
        "name": "original",
        "memory_slots": 1,
        "creg_sizes": [["c", 1]],
        "metadata": {"experiment": 1},
    }


@pytest.mark.parametrize("memory", [False, True])
def test_native_result_layouts(ddsim_backend: QDMIBackend, *, memory: bool) -> None:
    """Restore permutations, zero holes, and subsets without losing shot correlations."""
    backend = ddsim_backend
    circuit = QuantumCircuit(2, name="permuted")
    circuit.add_register(ClassicalRegister(2, "zebra"), ClassicalRegister(2, "alpha"))
    circuit.x(0)
    circuit.measure(0, 3)
    circuit.measure(1, 0)
    subset = QuantumCircuit(2, 2, name="subset")
    subset.x(1)
    subset.measure(1, 0)
    prepared = [
        serialize_program(
            native,
            target=backend.target_environment,
        )
        for native in (circuit, subset)
    ]
    job = backend.run(prepared, shots=4, memory=memory)
    result = job.result()
    assert result.get_counts("permuted") == {"10 00": 4}
    assert result.get_counts("subset") == {"01": 4}
    if memory:
        assert result.get_memory("permuted") == ["10 00"] * 4
        assert result.get_memory("subset") == ["01"] * 4


def test_result_layout_rejects_mismatched_circuit_width(ddsim_backend: QDMIBackend) -> None:
    """Reject a serializer whose result layout belongs to a different circuit."""
    backend = ddsim_backend
    native = QuantumCircuit(2, 2)
    native.measure(1, 0)
    program = serialize_program(
        native,
        target=backend.target_environment,
    )
    assert program.result_layout is not None
    vars(program)["_qiskit_header"]["memory_slots"] = 1
    with pytest.raises(JobError, match="classical width"):
        backend.run(program, shots=1)
    assert backend.last_job is None


@pytest.mark.parametrize("error", [RuntimeError("original failure"), KeyboardInterrupt()])
def test_collection_failure_preserves_every_job(
    ddsim_backend: QDMIBackend, monkeypatch: pytest.MonkeyPatch, error: BaseException
) -> None:
    """A failed decoder leaves the accepted job available for another read."""
    job = ddsim_backend.run([QuantumCircuit(1, 1)] * 3, shots=4, max_retries=2)
    handle = job.submissions[0].handle
    readout = MagicMock(wraps=job_module.readout, side_effect=[error, DEFAULT, DEFAULT])
    with monkeypatch.context() as patch:
        patch.setattr(job_module, "readout", readout)
        with pytest.raises(JobExecutionError if isinstance(error, Exception) else type(error)) as caught:
            job.result()
    assert caught.value is error or caught.value.__cause__ is error
    assert ddsim_backend.last_job is job
    if isinstance(error, Exception):
        assert isinstance(caught.value, JobExecutionError)
        assert caught.value.job is job
        assert readout.call_count == 3
    assert job.read_errors == {0: error}
    assert job.result().get_counts() == [{"0": 4}] * 3
    assert job.submissions[0].handle is handle
    assert not job.read_errors
    assert len(job.submissions) == 1


def test_stream_preserves_accepted_jobs(ddsim_backend: QDMIBackend, monkeypatch: pytest.MonkeyPatch) -> None:
    """Yield the accepted prefix before a later producer error."""
    suggest = MagicMock(return_value=2)
    monkeypatch.setattr("mqt.core.mlir._qdmi.Context.suggest_batch_size", suggest)
    circuit = QuantumCircuit(1, 1)
    circuit.measure(0, 0)

    def inputs() -> Iterator[QuantumCircuit]:
        for index in range(3):
            circuit.name = str(index)
            yield circuit
        msg = "producer failed"
        raise RuntimeError(msg)

    jobs: list[QDMIJob] = []
    with pytest.raises(RuntimeError, match="producer failed"):
        jobs.extend(ddsim_backend.submit_batches(inputs(), batch_size=10, shots=4))
    suggest.assert_called_once_with(10, 4, seed=None)
    (job,) = jobs
    assert len(job.programs) == 2
    assert ddsim_backend.last_job is job
    results = job.result().results
    assert results is not None
    assert [item.header["name"] for item in results] == ["0", "1"]
    assert job.result().get_counts() == [{"0": 4}] * 2


def test_stream_stops_on_submission_error(ddsim_backend: QDMIBackend, monkeypatch: pytest.MonkeyPatch) -> None:
    """Do not let a later generator exception hide an uncertain admission."""
    circuit = QuantumCircuit(1, 1)
    circuit.measure(0, 0)

    def inputs() -> Iterator[QuantumCircuit]:
        yield circuit
        yield circuit
        msg = "later error"
        raise LookupError(msg)

    stream = ddsim_backend.submit_batches(inputs(), batch_size=1, shots=3)
    first = next(stream)
    with monkeypatch.context() as patch:
        patch.setenv("MQT_CORE_DDSIM_PROGRAM_TRACE", "-")
        with pytest.raises(JobSubmissionError) as caught:
            next(stream)
    failed = caught.value.job
    assert failed is not None
    assert failed is ddsim_backend.last_job
    assert not failed.submissions
    assert failed.attempts(0)[0].failures[0].stage == "submission"
    assert first.result().get_counts() == {"0": 3}


def test_submission_error_preserves_native_attempts(
    ddsim_backend: QDMIBackend, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An error during submission leaves the whole program list uncertain."""
    with monkeypatch.context() as patch:
        # DDSIM rejects this trace path during submission, after accepting the programs.
        patch.setenv("MQT_CORE_DDSIM_PROGRAM_TRACE", "-")
        with pytest.raises(JobSubmissionError) as caught:
            ddsim_backend.run([QuantumCircuit(1, 1)] * 2, shots=4, max_retries=2)
    job = caught.value.job
    assert job is not None
    assert job is ddsim_backend.last_job
    assert not job.submissions
    assert job.collect() == (None, None)
    for index in range(2):
        (attempt,) = job.attempts(index)
        assert attempt.job_index is None
        assert attempt.program_count == 2
        assert attempt.failures[0].stage == "submission"
    with pytest.raises(ValueError, match="unknown"):
        job.resubmit([0, 1])
    job.resubmit([0, 1], allow_unknown=True)
    assert job.result().get_counts() == [{"0": 4}] * 2
    assert len(job.submissions) == 1
    assert [a.job_index for a in job.attempts(0)] == [None, 0]


def test_preparation_interruption_clears_last_job(ddsim_backend: QDMIBackend, monkeypatch: pytest.MonkeyPatch) -> None:
    """An interrupted new run cannot expose a preceding batch as its recovery handle."""
    backend = ddsim_backend
    previous = backend.run(QuantumCircuit(1, 1), shots=1)
    monkeypatch.setattr("mqt.core.plugins.qiskit.backend.serialize_program", MagicMock(side_effect=KeyboardInterrupt))
    with pytest.raises(KeyboardInterrupt):
        backend.run(QuantumCircuit(1, 1), shots=2)
    assert backend.last_job is None
    assert previous.result().get_counts() == {"0": 1}


@pytest.mark.parametrize(
    "options",
    [
        {"shots": 1.5},
        {"shots": True},
        {"memory": 1},
        {"max_retries": True},
        {"collection_threads": 0},
        {"unknown": None},
        {"reservation_id": "reserved"},
    ],
)
def test_invalid_options(ddsim_backend: QDMIBackend, options: dict[str, object]) -> None:
    """Reject ineffective or lossy options before submission."""
    backend = ddsim_backend
    with pytest.raises(CircuitValidationError):
        backend.run(QuantumCircuit(1, 1), parameter_values=None, **options)
    assert backend.last_job is None


def test_sampler_batching_and_mixed_shots(ddsim_backend: QDMIBackend) -> None:
    """Native Sampler batches all broadcasts with equal shots and preserves PUB order."""
    backend = ddsim_backend
    qc = QuantumCircuit(1, 1)
    theta = Parameter("theta")
    qc.ry(theta, 0)
    pubs = [
        SamplerPub.coerce((qc, {theta: values}), shots=shots) for values, shots in [([[0], [1]], 4), ([2], 8), ([3], 4)]
    ]
    result = backend.sampler().run(pubs).result()
    assert [result[i].data["c"].num_shots for i in range(len(result))] == [4, 8, 4]
    assert [result[i].data["c"].shape for i in range(len(result))] == [(2,), (), ()]
    assert result.metadata == {"version": 2}


@pytest.mark.parametrize(("grouping", "expected_jobs"), [(True, 2), (False, 4)])
def test_estimator_grouping_and_uncertainty(
    ddsim_backend: QDMIBackend, expected_jobs: int, monkeypatch: pytest.MonkeyPatch, *, grouping: bool
) -> None:
    """Group commuting terms and reuse duplicate terms across observables."""
    backend = ddsim_backend
    qc = QuantumCircuit(2)
    qc.metadata = {"experiment": "observable"}
    observables = [
        SparsePauliOp(["ZI", "IZ", "XI", "II"], np.array([1, 2, 3, 4])),  # spellchecker:disable-line
        SparsePauliOp("ZI"),
    ]
    monkeypatch.setattr(job_module, "readout", MagicMock(return_value={"counts": {"0x0": 4}}))
    result = backend.estimator(abelian_grouping=grouping).run([(qc, observables)], precision=0.5).result()
    assert backend.last_job is not None
    assert sum(len(s.inputs) for s in backend.last_job.submissions) == expected_jobs
    np.testing.assert_equal(result[0].data["evs"], [10, 1])
    np.testing.assert_equal(result[0].data["stds"], [0, 0])
    assert result[0].metadata == {"target_precision": 0.5, "shots": 4, "circuit_metadata": qc.metadata}


@pytest.mark.parametrize("memory", [False, True])
def test_nonpartitioned_classical_bits(ddsim_backend: QDMIBackend, *, memory: bool) -> None:
    """Keep one slot per circuit bit for shared registers and compiled loose bits."""
    qc = QuantumCircuit(2, name="shared", metadata={"source": "original"})
    qc.add_bits([Clbit(), Clbit(), Clbit()])
    qc.add_register(ClassicalRegister(bits=qc.clbits[:2], name="a"))
    qc.add_register(ClassicalRegister(bits=qc.clbits[1:], name="b"))
    qc.x(0)
    qc.measure([0, 1], [1, 0])
    loose = QuantumCircuit(1, name="loose")
    loose.add_bits([Clbit(), Clbit()])
    loose.x(0)
    loose.measure(0, 1)
    compiled = ddsim_backend.compile(loose)
    assert isinstance(compiled, CompiledProgram)
    result = ddsim_backend.run([qc, compiled], shots=4, memory=memory).result()
    assert result.get_counts("shared") == {"010": 4}
    assert result.get_counts("loose") == {"10": 4}
    assert result.results is not None
    assert result.results[0].header == {
        "name": "shared",
        "memory_slots": 3,
        "creg_sizes": [],
        "metadata": qc.metadata,
    }
    if memory:
        assert result.get_memory("shared") == ["010"] * 4
        assert result.get_memory("loose") == ["10"] * 4


def test_reversed_register_preserves_circuit_and_register_order(ddsim_backend: QDMIBackend) -> None:
    """Raw memory follows circuit positions and sampled register bits follow membership."""
    qc = QuantumCircuit(1)
    qc.add_bits([Clbit(), Clbit()])
    qc.add_register(ClassicalRegister(bits=qc.clbits[::-1], name="reversed"))
    qc.x(0)
    qc.measure(0, 0)
    raw = ddsim_backend.run(qc, shots=1, memory=True).result()
    assert raw.get_counts() == {"01": 1}
    assert raw.get_memory() == ["01"]
    sampled = ddsim_backend.sampler().run([qc], shots=1).result()[0]
    assert sampled.data["reversed"].get_bitstrings() == ["10"]


def test_estimator_mixed_precision(ddsim_backend: QDMIBackend) -> None:
    """Native precision groups retain input order and PUB-specific metadata."""
    backend = ddsim_backend
    qc = QuantumCircuit(1)
    pubs = [EstimatorPub.coerce((qc, "Z"), precision=precision) for precision in [0.5, 0.25, 0.5]]
    result = backend.estimator().run(pubs).result()
    assert [result[i].metadata["shots"] for i in range(len(result))] == [4, 16, 4]


def test_estimator_nonzero_uncertainty(ddsim_backend: QDMIBackend, monkeypatch: pytest.MonkeyPatch) -> None:
    """Combine individual standard errors with the absolute Pauli coefficients."""
    backend = ddsim_backend
    monkeypatch.setattr(job_module, "readout", MagicMock(return_value={"counts": {hex(i): 1 for i in range(4)}}))
    op = SparsePauliOp(["ZI", "IZ", "II"], np.array([2, 3, 4]))  # spellchecker:disable-line
    result = backend.estimator().run([(QuantumCircuit(2), [op, "ZI", "ZI"])], precision=0.5).result()[0]
    np.testing.assert_equal(result.data["evs"], [4, 0, 0])
    np.testing.assert_equal(result.data["stds"], [2.5, 0.5, 0.5])


@pytest.mark.parametrize("limit", [-1, True, 0.5, float("inf")])
def test_direct_job_rejects_invalid_retry_limit(ddsim_backend: QDMIBackend, limit: object) -> None:
    """Direct construction must enforce the same retry limit as backend.run()."""
    backend = ddsim_backend
    program = serialize_program(QuantumCircuit(1, 1), target=backend.target_environment)
    with pytest.raises(ValueError, match="max_retries"):
        QDMIJob(backend, [program], shots=4, memory=False, max_retries=cast("int", limit))
    assert backend.last_job is None


@pytest.mark.parametrize("sequence", [False, True])
def test_compile_retains_source_header(ddsim_backend: QDMIBackend, *, sequence: bool) -> None:
    """Compiled artifacts keep source metadata even when source objects change."""
    backend = ddsim_backend
    circuit = QuantumCircuit(1, 1, name="original", metadata={"nested": {"value": 1}})
    circuit.measure(0, 0)

    def circuits() -> Iterator[QuantumCircuit]:
        yield circuit
        circuit.metadata["nested"]["value"] = 2

    prepared = backend.compile(circuits() if sequence else circuit)
    assert isinstance(prepared, list if sequence else CompiledProgram)
    circuit.name = "mutated"
    circuit.metadata["nested"]["value"] = 3
    result = backend.run(prepared, shots=1).result()
    assert result.results is not None
    assert result.results[0].header == {
        "name": "original",
        "memory_slots": 1,
        "creg_sizes": [["c", 1]],
        "metadata": {"nested": {"value": 1}},
    }


def test_compiled_environment_preflight(monkeypatch: pytest.MonkeyPatch) -> None:
    """Accept equivalent snapshots and reject incompatible batches before dispatch."""
    backend = QDMIBackend(open_ddsim_device(2))
    circuit = QuantumCircuit(1, 1)
    circuit.measure(0, 0)
    snapshot = TargetEnvironment.from_device(backend.device)
    equivalent = serialize_program(circuit, target=snapshot)
    assert backend.run(equivalent, shots=1).result().get_counts() == {"0": 1}

    incompatible = serialize_program(circuit, target=TargetEnvironment.from_device(open_ddsim_device(1)))
    qpy = TargetEnvironment(snapshot.target, PayloadSpecification.from_program_format(ProgramFormat.QPY))
    unsupported = serialize_program(circuit, target=qpy)
    submit = MagicMock(side_effect=AssertionError("submitted before checking the complete batch"))
    monkeypatch.setattr("mqt.core.qdmi.Batch.submit", submit)
    for program, reason in [(incompatible, "incompatible.*ordered site"), (unsupported, "does not support")]:
        with pytest.raises(ValueError, match=reason):
            backend.run([equivalent, program], shots=1)
    submit.assert_not_called()


@pytest.mark.parametrize("width", [0, 3])
def test_generic_compiled_header(ddsim_backend: QDMIBackend, width: int) -> None:
    """Text inputs require a classical output and preserve its logical width."""
    backend = ddsim_backend
    source = "OPENQASM 3; qubit q;" + (f"bit[{width}] c = 0; c[0] = measure q;" if width else "")
    program = compile_program(source, target=TargetEnvironment.from_device(backend.device))
    assert isinstance(program, CompiledProgram)
    if not width:
        with pytest.raises(CircuitValidationError, match="classical bit"):
            backend.run(program, shots=1)
        return
    result = backend.run(program, shots=1).result()
    assert result.results is not None
    assert result.results[0].header["memory_slots"] == width
    assert result.results[0].header["creg_sizes"] == [["c", width]]


def test_compiled_alternative_format_runs_on_ddsim(monkeypatch: pytest.MonkeyPatch) -> None:
    """Foreign artifacts use supported transports without calibrated snapshots."""
    backend = QDMIBackend(open_ddsim_device(1))
    circuit = QuantumCircuit(1, 1)
    circuit.x(0)
    circuit.measure(0, 0)
    artifact = serialize_program(
        circuit,
        target=TargetEnvironment.from_device(backend.device, program_format=ProgramFormat.QIR_ADAPTIVE_MODULE),
    )
    default = backend.compile(circuit, options=CompilationOptions(seed=42))
    assert isinstance(default, CompiledProgram)
    assert default.program_format != artifact.program_format
    monkeypatch.setattr(
        TargetEnvironment, "from_device", MagicMock(side_effect=AssertionError("submission requested calibration"))
    )
    assert backend.run([default, artifact], shots=4).result().get_counts() == [{"1": 4}, {"1": 4}]


def test_mixed_batch_parameter_bindings(ddsim_backend: QDMIBackend) -> None:
    """Validate all entries before dispatching a mixed batch."""
    backend = ddsim_backend
    circuit = QuantumCircuit(1, 1)
    circuit.measure(0, 0)
    program = backend.compile(circuit)
    assert isinstance(program, CompiledProgram)
    with pytest.raises(CircuitValidationError, match="Parameter bindings do not apply"):
        backend.run([circuit, program], parameter_values=[{}, {}])
    with pytest.raises(CircuitValidationError, match="Failed to bind parameters for circuit 0"):
        backend.run([circuit, program], parameter_values=[None, None])
    with pytest.raises(CircuitValidationError, match="QuantumCircuit or CompiledProgram"):
        backend.run([program, "invalid"])  # ty: ignore[invalid-argument-type] Exercise invalid user input.
    assert backend.last_job is None

    result = backend.run([circuit, program], parameter_values=[{}, None], shots=4).result()
    assert result.get_counts() == [{"0": 4}, {"0": 4}]


def test_job_requires_bit_results(ddsim_backend: QDMIBackend) -> None:
    """Native numeric outputs cannot be silently treated as Qiskit bitstrings."""
    backend = ddsim_backend
    with pytest.raises(ValueError, match="at least one compiled program"):
        QDMIJob(backend, [], shots=1, memory=False)
    program = compile_program(
        "OPENQASM 3; output int[32] result; result = 7;",
        target=TargetEnvironment.from_device(backend.device),
    )
    assert isinstance(program, CompiledProgram)
    assert program.result_width is None
    with pytest.raises(JobError, match="Boolean or classical-bit outputs"):
        backend.run(program)
    assert backend.last_job is None


@pytest.mark.parametrize("sequence", [False, True])
def test_compile_applies_provider_preprocessing(
    ddsim_backend: QDMIBackend, monkeypatch: pytest.MonkeyPatch, *, sequence: bool
) -> None:
    """Provider input requirements apply before either compilation or submission."""
    backend = ddsim_backend

    def require_measurement(circuit: QuantumCircuit) -> QuantumCircuit:
        if "measure" not in circuit.count_ops():
            msg = "At least one measurement is required"
            raise CircuitValidationError(msg)
        return circuit

    monkeypatch.setattr(backend, "_preprocess_circuit", require_measurement)
    circuit = QuantumCircuit(1, 1)
    with pytest.raises(CircuitValidationError, match="measurement"):
        backend.compile([circuit] if sequence else circuit)
    with pytest.raises(CircuitValidationError, match="measurement"):
        compile_program([circuit] if sequence else circuit, target=backend)
    circuit.measure(0, 0)
    prepared = backend.compile([circuit] if sequence else circuit)
    assert isinstance(prepared, list if sequence else CompiledProgram)
    assert backend.last_job is None


@pytest.mark.parametrize("native_first", [False, True])
def test_mixed_artifacts_check_a_fresh_destination(monkeypatch: pytest.MonkeyPatch, *, native_first: bool) -> None:
    """A backend-native artifact cannot hide a foreign artifact's fresh preflight."""
    backend = QDMIBackend(open_ddsim_device(4))
    other = QDMIBackend(open_ddsim_device(8))
    circuit = QuantumCircuit(1, 1)
    circuit.measure(0, 0)
    native = backend.compile(circuit)
    assert isinstance(native, CompiledProgram)
    foreign = serialize_program(circuit, target=other.target_environment)

    def unexpected_submission(*_args: object, **_kwargs: object) -> None:
        pytest.fail("submitted before checking the complete batch")

    monkeypatch.setattr("mqt.core.qdmi.Batch.submit", unexpected_submission)
    programs = [native, foreign] if native_first else [foreign, native]
    with pytest.raises(ValueError, match="ordered site mapping differs"):
        backend.run(programs, shots=4)
